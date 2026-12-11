create table if not exists public.user_profiles (
    user_id uuid primary key references auth.users (id) on delete cascade,
    email text not null,
    portal_role text not null constraint user_profiles_portal_role_check check (portal_role in ('emt', 'er')),
    status text not null constraint user_profiles_status_check check (status in ('approved', 'pending'))
);

do $$
begin
    if not exists (
        select 1 from pg_constraint
        where conrelid = 'public.user_profiles'::regclass
          and conname = 'user_profiles_auth_user_fk'
    ) then
        alter table public.user_profiles
            add constraint user_profiles_auth_user_fk
            foreign key (user_id) references auth.users (id) on delete cascade;
    end if;
    if not exists (
        select 1 from pg_constraint
        where conrelid = 'public.user_profiles'::regclass
          and conname = 'user_profiles_portal_role_check'
    ) then
        alter table public.user_profiles
            add constraint user_profiles_portal_role_check
            check (portal_role in ('emt', 'er'));
    end if;
    if not exists (
        select 1 from pg_constraint
        where conrelid = 'public.user_profiles'::regclass
          and conname = 'user_profiles_status_check'
    ) then
        alter table public.user_profiles
            add constraint user_profiles_status_check
            check (status in ('approved', 'pending'));
    end if;
end;
$$;

alter table public.user_profiles enable row level security;

create or replace function public.handle_new_auth_user()
returns trigger
language plpgsql
security definer
set search_path = ''
as $$
declare
    requested_role text;
begin
    requested_role := new.raw_user_meta_data ->> 'portal_role';
    if requested_role is null or requested_role not in ('emt', 'er') then
        requested_role := 'er';
    end if;

    insert into public.user_profiles (user_id, email, portal_role, status)
    values (
        new.id,
        new.email,
        requested_role,
        case when requested_role = 'emt' then 'approved' else 'pending' end
    );
    return new;
end;
$$;

drop trigger if exists on_auth_user_created on auth.users;
create trigger on_auth_user_created
    after insert on auth.users
    for each row execute procedure public.handle_new_auth_user();

create or replace function public.sync_auth_user_email()
returns trigger
language plpgsql
security definer
set search_path = ''
as $$
begin
    update public.user_profiles
    set email = new.email
    where user_id = new.id;
    return new;
end;
$$;

drop trigger if exists on_auth_user_email_updated on auth.users;
create trigger on_auth_user_email_updated
    after update of email on auth.users
    for each row execute procedure public.sync_auth_user_email();

insert into public.user_profiles (user_id, email, portal_role, status)
select u.id, u.email, 'er', 'pending'
from auth.users as u
left join public.user_profiles as p on p.user_id = u.id
where p.user_id is null
  and u.raw_user_meta_data ->> 'portal_role' = 'er'
on conflict (user_id) do nothing;

-- ---------------------------------------------------------------------------------------------
-- Two-way conversation (attender / EMT <-> ER clinician) and AI copilot suggestions.
-- The backend creates these tables too (SQLModel create_all) and connects as the table owner, so
-- it is not limited by the policies below. The policies only govern direct Supabase (PostgREST /
-- Realtime) access with a signed-in user's token: read-only, for approved portal users, and an
-- EMT account sees only attender-side suggestions while an ER account sees only ER suggestions.
-- Nobody can insert, update or delete through the API; anon has no access at all.
-- Timestamps are ISO-8601 text, matching the cases / audit_logs tables.
-- ---------------------------------------------------------------------------------------------

create table if not exists public.case_messages (
    id text primary key,
    case_id text not null,
    sender_role text not null constraint case_messages_sender_role_check
        check (sender_role in ('attender', 'emt', 'er_clinician', 'ai_assistant', 'system')),
    message_type text not null constraint case_messages_message_type_check
        check (message_type in ('voice', 'text', 'acuity_alert')),
    audio_path text,
    audio_mime_type text,
    duration_sec double precision,
    raw_transcript text,
    translated_text text,
    detected_language text constraint case_messages_detected_language_check
        check (detected_language is null or detected_language in ('en', 'ta', 'hi', 'mixed')),
    created_at text not null,
    read_at text,
    meta_json text
);
create index if not exists ix_case_messages_case_id on public.case_messages (case_id);
create index if not exists ix_case_messages_created_at on public.case_messages (created_at);

create table if not exists public.ai_suggestions (
    id text primary key,
    case_id text not null,
    target_role text not null constraint ai_suggestions_target_role_check
        check (target_role in ('er_clinician', 'attender')),
    suggestion_text text not null,
    translated_suggestion text,
    category text not null constraint ai_suggestions_category_check
        check (category in ('missing_atmist', 'red_flag', 'clarification', 'reassurance')),
    rationale text not null default '',
    priority text not null default 'normal' constraint ai_suggestions_priority_check
        check (priority in ('high', 'normal')),
    status text not null default 'active' constraint ai_suggestions_status_check
        check (status in ('active', 'used', 'dismissed', 'superseded')),
    created_at text not null,
    provider text
);
create index if not exists ix_ai_suggestions_case_id on public.ai_suggestions (case_id);
create index if not exists ix_ai_suggestions_status on public.ai_suggestions (status);
create index if not exists ix_ai_suggestions_created_at on public.ai_suggestions (created_at);

alter table public.case_messages enable row level security;
alter table public.ai_suggestions enable row level security;

revoke all on public.case_messages from anon;
revoke all on public.ai_suggestions from anon;
revoke insert, update, delete on public.case_messages from authenticated;
revoke insert, update, delete on public.ai_suggestions from authenticated;
grant select on public.case_messages to authenticated;
grant select on public.ai_suggestions to authenticated;

drop policy if exists case_messages_select_approved on public.case_messages;
create policy case_messages_select_approved on public.case_messages
    for select to authenticated
    using (
        exists (
            select 1 from public.user_profiles p
            where p.user_id = (select auth.uid())
              and p.status = 'approved'
              and p.portal_role in ('emt', 'er')
        )
    );

drop policy if exists ai_suggestions_select_own_side on public.ai_suggestions;
create policy ai_suggestions_select_own_side on public.ai_suggestions
    for select to authenticated
    using (
        exists (
            select 1 from public.user_profiles p
            where p.user_id = (select auth.uid())
              and p.status = 'approved'
              and (
                  (p.portal_role = 'er' and ai_suggestions.target_role = 'er_clinician')
                  or (p.portal_role = 'emt' and ai_suggestions.target_role = 'attender')
              )
        )
    );
