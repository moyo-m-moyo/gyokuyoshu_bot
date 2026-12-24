-- Gyokuyoshu Bluesky Bot - Cloudflare D1 Schema (0001_init.sql)
-- Note: Do NOT include BEGIN TRANSACTION / COMMIT for Cloudflare D1 remote --file compatibility.

CREATE TABLE IF NOT EXISTS poems (
  number INTEGER PRIMARY KEY,
  number_raw TEXT NOT NULL,
  volume TEXT NOT NULL,
  category TEXT NOT NULL,
  author TEXT NOT NULL,
  kotobagaki TEXT NOT NULL,
  waka_display TEXT NOT NULL,
  notes_text TEXT,
  reply_number INTEGER REFERENCES poems(number),
  is_selectable INTEGER NOT NULL CHECK (is_selectable IN (0, 1)),
  source_url TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_poems_selectable ON poems (is_selectable, number);

CREATE TABLE IF NOT EXISTS poem_seasons (
  poem_number INTEGER NOT NULL REFERENCES poems(number),
  season TEXT NOT NULL,
  PRIMARY KEY (poem_number, season)
);

CREATE INDEX IF NOT EXISTS idx_poem_seasons_season ON poem_seasons (season, poem_number);

CREATE TABLE IF NOT EXISTS poem_time_slots (
  poem_number INTEGER NOT NULL REFERENCES poems(number),
  time_slot TEXT NOT NULL,
  PRIMARY KEY (poem_number, time_slot)
);

CREATE INDEX IF NOT EXISTS idx_poem_time_slots_slot ON poem_time_slots (time_slot, poem_number);

CREATE TABLE IF NOT EXISTS poem_events (
  poem_number INTEGER NOT NULL REFERENCES poems(number),
  event_id TEXT NOT NULL,
  PRIMARY KEY (poem_number, event_id)
);

CREATE INDEX IF NOT EXISTS idx_poem_events_event_id ON poem_events (event_id, poem_number);

CREATE TABLE IF NOT EXISTS calendar_days (
  jst_date TEXT PRIMARY KEY,
  active_season TEXT NOT NULL,
  active_events_json TEXT NOT NULL,
  lunar_year INTEGER NOT NULL,
  lunar_month INTEGER NOT NULL,
  lunar_day INTEGER NOT NULL,
  is_leap_month INTEGER NOT NULL CHECK (is_leap_month IN (0, 1)),
  solar_term TEXT
);

CREATE TABLE IF NOT EXISTS post_history (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  jst_date TEXT NOT NULL,
  jst_hour INTEGER NOT NULL CHECK (jst_hour BETWEEN 0 AND 23),
  poem_number INTEGER NOT NULL REFERENCES poems(number),
  reply_poem_number INTEGER REFERENCES poems(number),
  selection_mode TEXT NOT NULL,
  post_uri TEXT,
  reply_uri TEXT,
  created_at TEXT NOT NULL
);

CREATE UNIQUE INDEX IF NOT EXISTS idx_post_history_unique_date_poem
  ON post_history (jst_date, poem_number);

CREATE INDEX IF NOT EXISTS idx_post_history_jst_date
  ON post_history (jst_date, id);

CREATE TABLE IF NOT EXISTS bsky_session (
  id INTEGER PRIMARY KEY CHECK (id = 1),
  did TEXT NOT NULL,
  handle TEXT NOT NULL,
  access_jwt TEXT NOT NULL,
  refresh_jwt TEXT NOT NULL,
  updated_at TEXT NOT NULL
);
