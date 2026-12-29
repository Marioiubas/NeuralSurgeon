-- The event log is the only truth. Everything else is rebuilt from it.

create table if not exists runs (
    run         text primary key,
    config      text not null,
    data_origin text not null default 'synthetic-simulation' check (data_origin = 'synthetic-simulation')
);

create table if not exists events (
    run         text    not null references runs,
    seq         bigint  not null check (seq >= 1),
    t           bigint  not null check (t >= 0),
    type        text    not null,
    episode     text,
    ticket      text,
    command_key text,
    is_main     boolean not null,
    prev_sha256 text    not null,
    sha256      text    not null,
    -- The canonical JSON of the whole event, byte for byte.
    line        text    not null check (line::jsonb ->> 'data_origin' = 'synthetic-simulation'),
    primary key (run, seq),
    unique (run, prev_sha256)
);

-- One command key has at most one effect, even if the engine is wrong.
create unique index if not exists one_effect_per_key on events (run, command_key) where is_main;

create or replace function events_are_append_only() returns trigger language plpgsql as $$
begin
    raise exception 'events are append-only';
end $$;

-- What a worker with a language model needs to go on after a restart (`B6B_REGISTRATION.md`). It is no event: the log
-- above stays the only truth about the business. An entry is written once.
create table if not exists notebook (
    run           text   not null references runs,
    episode       text   not null,
    step          bigint not null check (step >= 0),
    part          text   not null check (part in ('answer', 'results')),
    lease         bigint not null check (lease >= 1),
    after_seq     bigint not null, -- how long the log was
    prompt_sha256 text,            -- what the answer answers
    body          text   not null check (body::json is not null),
    primary key (run, episode, step, part)
);

-- Entries that a worker wanted to write after it had lost its ticket. Kept only to be counted.
create table if not exists notebook_refused (
    run text not null, episode text not null, step bigint not null, part text not null, lease bigint not null
);

create or replace function notebook_is_final() returns trigger language plpgsql as $$
begin
    raise exception 'entries of the notebook are final';
end $$;

create or replace trigger notebook_no_change before update or delete on notebook
    for each row execute function notebook_is_final();
create or replace trigger notebook_no_truncate before truncate on notebook
    for each statement execute function notebook_is_final();

create or replace trigger events_no_change before update or delete on events
    for each row execute function events_are_append_only();
create or replace trigger events_no_truncate before truncate on events
    for each statement execute function events_are_append_only();
