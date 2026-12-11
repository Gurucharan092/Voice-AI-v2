import { useCallback, useEffect, useRef, useState } from 'react';
import { wsUrl } from '../lib/api';
import { getAccessToken } from '../lib/supabase';
import type { ConversationEvent } from '../types/conversation';

/**
 * Live channel for one case's conversation (/ws/cases/<id>), shared by the attender / EMT and the
 * ER portals. Reconnects with backoff; onReconnect lets the caller refetch history it may have missed.
 * send() is used for presence ("ER Doctor is recording...").
 */
export function useConversationSocket(
  caseId: string | null,
  onEvent: (evt: ConversationEvent) => void,
  onReconnect?: () => void,
) {
  const [connected, setConnected] = useState(false);
  const wsRef = useRef<WebSocket | null>(null);
  const onEventRef = useRef(onEvent);
  const onReconnectRef = useRef(onReconnect);
  onEventRef.current = onEvent;
  onReconnectRef.current = onReconnect;

  useEffect(() => {
    if (!caseId) {
      setConnected(false);
      return;
    }
    let closedByEffect = false;
    let retryMs = 1000;
    let retryTimer: number | undefined;

    const connect = async () => {
      if (closedByEffect) return;
      const token = await getAccessToken();
      if (closedByEffect) return;
      if (!token) {
        retryTimer = window.setTimeout(connect, retryMs);
        retryMs = Math.min(retryMs * 2, 10000);
        return;
      }
      const ws = new WebSocket(wsUrl(`/ws/cases/${encodeURIComponent(caseId)}`), ['bearer', token]);
      wsRef.current = ws;
      ws.onopen = () => {
        setConnected(true);
        retryMs = 1000;
        onReconnectRef.current?.();
      };
      ws.onmessage = (event) => {
        try {
          onEventRef.current(JSON.parse(event.data) as ConversationEvent);
        } catch {
          // Ignore non-JSON frames
        }
      };
      ws.onclose = () => {
        setConnected(false);
        if (wsRef.current === ws) wsRef.current = null;
        if (!closedByEffect) {
          retryTimer = window.setTimeout(connect, retryMs);
          retryMs = Math.min(retryMs * 2, 10000);
        }
      };
      ws.onerror = () => ws.close();
    };

    void connect();
    return () => {
      closedByEffect = true;
      if (retryTimer) window.clearTimeout(retryTimer);
      wsRef.current?.close();
      wsRef.current = null;
    };
  }, [caseId]);

  const send = useCallback((payload: unknown) => {
    const ws = wsRef.current;
    if (ws && ws.readyState === WebSocket.OPEN) {
      try {
        ws.send(JSON.stringify(payload));
      } catch {
        // Best effort (presence only)
      }
    }
  }, []);

  return { connected, send };
}
