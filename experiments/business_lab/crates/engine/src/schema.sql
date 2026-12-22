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

create or replace trigger events_no_change before update or delete on events
    for each row execute function events_are_append_only();
create or replace trigger events_no_truncate before truncate on events
    for each statement execute function events_are_append_only();
