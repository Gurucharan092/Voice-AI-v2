let sharedAudioCtx: AudioContext | null = null;

export function getAudioContext(): AudioContext {
  if (!sharedAudioCtx) {
    const AudioCtx = window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
    sharedAudioCtx = new AudioCtx();
  }
  return sharedAudioCtx;
}

export async function unlockAudio(): Promise<void> {
  try {
    const ctx = getAudioContext();
    if (ctx.state === 'suspended') {
      await ctx.resume();
    }
    // Silent 1-sample buffer to unlock mobile Safari/Chrome audio
    const buffer = ctx.createBuffer(1, 1, 22050);
    const source = ctx.createBufferSource();
    source.buffer = buffer;
    source.connect(ctx.destination);
    source.start(0);
  } catch {
    // Best-effort unlock
  }
}

export function playBeep(freq = 880, durationMs = 160): Promise<void> {
  return new Promise((resolve) => {
    try {
      const ctx = getAudioContext();
      const osc = ctx.createOscillator();
      const gain = ctx.createGain();
      osc.type = 'sine';
      osc.frequency.value = freq;
      gain.gain.setValueAtTime(0.18, ctx.currentTime);
      gain.gain.exponentialRampToValueAtTime(0.001, ctx.currentTime + durationMs / 1000);
      osc.connect(gain);
      gain.connect(ctx.destination);
      osc.start();
      window.setTimeout(() => {
        osc.stop();
        resolve();
      }, durationMs);
    } catch {
      resolve();
    }
  });
}

export function playErChime(urgent = false): void {
  try {
    const ctx = getAudioContext();
    const notes = urgent ? [784, 988, 1175] : [587, 784];
    notes.forEach((freq, idx) => {
      const osc = ctx.createOscillator();
      const gain = ctx.createGain();
      const startAt = ctx.currentTime + idx * 0.14;
      osc.type = 'triangle';
      osc.frequency.value = freq;
      gain.gain.setValueAtTime(0.22, startAt);
      gain.gain.exponentialRampToValueAtTime(0.001, startAt + 0.25);
      osc.connect(gain);
      gain.connect(ctx.destination);
      osc.start(startAt);
      osc.stop(startAt + 0.26);
    });
  } catch {
    // Ignore if browser has not unlocked audio yet
  }
}

function loadVoices(): Promise<SpeechSynthesisVoice[]> {
  return new Promise((resolve) => {
    const voices = window.speechSynthesis.getVoices();
    if (voices.length) {
      resolve(voices);
      return;
    }
    // Chrome loads voices asynchronously
    const timer = window.setTimeout(() => resolve(window.speechSynthesis.getVoices()), 1000);
    window.speechSynthesis.onvoiceschanged = () => {
      window.clearTimeout(timer);
      resolve(window.speechSynthesis.getVoices());
    };
  });
}

/**
 * Plays a follow-up question. Order: pre-generated mp3 (/prompts/<lang>/<id>.mp3, made by
 * backend/scripts/generate_prompt_audio.py) -> device Tamil/Hindi voice -> English voice reading the
 * English version when the device has no voice for that language.
 */
export async function speakPrompt(
  questionId: string,
  language: 'ta' | 'hi' | 'en',
  fallbackText: string,
  englishText?: string,
): Promise<void> {
  const staticUrl = `/prompts/${language}/${questionId}.mp3`;
  try {
    const res = await fetch(staticUrl, { method: 'HEAD' });
    const type = res.headers.get('content-type') || '';
    // Vite's dev server answers unknown paths with index.html (200), so check it is really audio
    if (res.ok && type.startsWith('audio')) {
      await new Promise<void>((resolve) => {
        const audio = new Audio(staticUrl);
        audio.onended = () => resolve();
        audio.onerror = () => resolve();
        audio.play().catch(() => resolve());
      });
      return;
    }
  } catch {
    // Fall through to Web Speech Synthesis
  }

  if (!('speechSynthesis' in window)) {
    return;
  }

  const wanted = language === 'ta' ? 'ta' : language === 'hi' ? 'hi' : 'en';
  const voices = await loadVoices();
  const nativeVoice = voices.find((v) => v.lang.toLowerCase().startsWith(wanted));
  const useEnglish = wanted !== 'en' && !nativeVoice && Boolean(englishText);
  const text = useEnglish ? (englishText as string) : fallbackText;
  const voice = useEnglish
    ? voices.find((v) => v.lang.toLowerCase() === 'en-in') || voices.find((v) => v.lang.toLowerCase().startsWith('en'))
    : nativeVoice;

  await new Promise<void>((resolve) => {
    window.speechSynthesis.cancel();
    const utter = new SpeechSynthesisUtterance(text);
    utter.lang = useEnglish ? 'en-IN' : language === 'ta' ? 'ta-IN' : language === 'hi' ? 'hi-IN' : 'en-IN';
    if (voice) utter.voice = voice;
    utter.rate = 1.0;
    const timeout = window.setTimeout(resolve, 8000);
    utter.onend = () => {
      window.clearTimeout(timeout);
      resolve();
    };
    utter.onerror = () => {
      window.clearTimeout(timeout);
      resolve();
    };
    window.speechSynthesis.speak(utter);
  });
}

/** Speak a dynamic sentence (the vitals read-back) with an Indian-English voice. */
export async function speakText(text: string): Promise<void> {
  if (!text || !('speechSynthesis' in window)) return;
  const voices = await loadVoices();
  const voice =
    voices.find((v) => v.lang.toLowerCase() === 'en-in') || voices.find((v) => v.lang.toLowerCase().startsWith('en'));
  await new Promise<void>((resolve) => {
    window.speechSynthesis.cancel();
    const utter = new SpeechSynthesisUtterance(text);
    utter.lang = 'en-IN';
    if (voice) utter.voice = voice;
    utter.rate = 0.95; // numbers must be heard clearly over a siren
    const timeout = window.setTimeout(resolve, 15000);
    utter.onend = () => {
      window.clearTimeout(timeout);
      resolve();
    };
    utter.onerror = () => {
      window.clearTimeout(timeout);
      resolve();
    };
    window.speechSynthesis.speak(utter);
  });
}

export function detectRecorderFormat(): { mimeType: string; extension: string } {
  const candidates = [
    { mimeType: 'audio/webm;codecs=opus', extension: 'webm' },
    { mimeType: 'audio/webm', extension: 'webm' },
    { mimeType: 'audio/mp4', extension: 'mp4' },
    { mimeType: 'audio/ogg;codecs=opus', extension: 'ogg' },
  ];
  for (const c of candidates) {
    if (typeof MediaRecorder !== 'undefined' && MediaRecorder.isTypeSupported(c.mimeType)) {
      return c;
    }
  }
  return { mimeType: '', extension: 'webm' };
}


/**
 * Speak any sentence in the attender's language (incoming ER text in hands-free mode, or a tapped
 * prompt). Falls back to English text with an Indian-English voice when the device has no Tamil /
 * Hindi voice and an English version exists.
 */
export async function speakInLanguage(text: string, language: 'ta' | 'hi' | 'en', englishFallback?: string): Promise<void> {
  if (!text || !('speechSynthesis' in window)) return;
  const voices = await loadVoices();
  const nativeVoice = voices.find((v) => v.lang.toLowerCase().startsWith(language));
  const useEnglish = language !== 'en' && !nativeVoice && Boolean(englishFallback);
  const say = useEnglish ? (englishFallback as string) : text;
  const voice = useEnglish || language === 'en'
    ? voices.find((v) => v.lang.toLowerCase() === 'en-in') || voices.find((v) => v.lang.toLowerCase().startsWith('en'))
    : nativeVoice;
  await new Promise<void>((resolve) => {
    window.speechSynthesis.cancel();
    const utter = new SpeechSynthesisUtterance(say);
    utter.lang = useEnglish || language === 'en' ? 'en-IN' : language === 'ta' ? 'ta-IN' : 'hi-IN';
    if (voice) utter.voice = voice;
    utter.rate = 0.95;
    const timeout = window.setTimeout(resolve, 20000);
    utter.onend = () => {
      window.clearTimeout(timeout);
      resolve();
    };
    utter.onerror = () => {
      window.clearTimeout(timeout);
      resolve();
    };
    window.speechSynthesis.speak(utter);
  });
}
