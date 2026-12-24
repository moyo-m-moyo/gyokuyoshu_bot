/**
 * Minimal Cloudflare D1-compatible wrapper over Node.js built-in node:sqlite
 * for zero-dependency integration testing.
 */

import { readFileSync } from "node:fs";
import { DatabaseSync } from "node:sqlite";
import { fileURLToPath } from "node:url";

const MIGRATIONS_DIR = new URL("../../migrations/", import.meta.url);

export class SqliteD1Adapter {
  /**
   * @param {DatabaseSync} db
   */
  constructor(db) {
    this.db = db;
  }

  /**
   * @param {string} sql
   */
  prepare(sql) {
    const db = this.db;
    let bound = [];
    const statementApi = {
      bind(...params) {
        bound = params;
        return statementApi;
      },
      async first() {
        const stmt = db.prepare(sql);
        const row = stmt.get(...bound);
        return row === undefined ? null : { ...row };
      },
      async all() {
        const stmt = db.prepare(sql);
        const rows = stmt.all(...bound).map((r) => ({ ...r }));
        return { success: true, results: rows };
      },
      async run() {
        const stmt = db.prepare(sql);
        const info = stmt.run(...bound);
        return {
          success: true,
          meta: {
            changes: info.changes,
            last_row_id: info.lastInsertRowid,
          },
        };
      },
    };
    return statementApi;
  }

  /**
   * @param {string} sql
   */
  execSql(sql) {
    this.db.exec(sql);
  }

  close() {
    this.db.close();
  }
}

/**
 * Create an in-memory D1 database initialized with 0001_init.sql and optionally
 * seeded with 0002_seed_poems.sql and 0003_seed_calendar.sql.
 * @param {{ seed?: boolean }} [options]
 */
export function createTestD1({ seed = false } = {}) {
  const db = new DatabaseSync(":memory:");
  db.exec("PRAGMA foreign_keys = ON;");
  const adapter = new SqliteD1Adapter(db);

  const files = seed
    ? ["0001_init.sql", "0002_seed_poems.sql", "0003_seed_calendar.sql"]
    : ["0001_init.sql"];

  for (const name of files) {
    const path = fileURLToPath(new URL(name, MIGRATIONS_DIR));
    adapter.execSql(readFileSync(path, "utf8"));
  }
  return adapter;
}
