/**
 * Post formatting and Bluesky grapheme length validation.
 *
 * Confirmed format (no hashtags):
 *   {kotobagaki}
 *   {waka_display}
 *   — {author}（玉葉和歌集・{category}・#{number}）
 *
 * - Omit line 1 if kotobagaki is empty.
 * - Omit author if empty: `— 玉葉和歌集・{category}・#{number}`
 * - Reply poem (返歌) uses the same format as reply #2.
 * - Left note (左注) uses `【左注】{notes_text}` as reply #2.
 */

export const MAX_BSKY_GRAPHEMES = 300;

const graphemeSegmenter = new Intl.Segmenter("ja", { granularity: "grapheme" });

/**
 * Count Unicode grapheme clusters as measured by Bluesky AT Protocol.
 * @param {string} text
 * @returns {number}
 */
export function countGraphemes(text) {
  if (typeof text !== "string") {
    throw new TypeError("text must be a string");
  }
  let count = 0;
  for (const _ of graphemeSegmenter.segment(text)) {
    count += 1;
  }
  return count;
}

/**
 * Assert that a post text is non-empty and within Bluesky's grapheme limit.
 * @param {string} text
 * @param {number} [maxGraphemes]
 * @returns {number} grapheme count
 */
export function assertPostLength(text, maxGraphemes = MAX_BSKY_GRAPHEMES) {
  const count = countGraphemes(text);
  if (count === 0) {
    throw new Error("Formatted post text must not be empty");
  }
  if (count > maxGraphemes) {
    throw new RangeError(
      `Post exceeds Bluesky grapheme limit (${count} > ${maxGraphemes})`
    );
  }
  return count;
}

/**
 * Format a single poem post according to confirmed specification.
 * @param {{ number: number, category: string, author?: string | null, kotobagaki?: string | null, waka_display: string }} poem
 * @returns {string}
 */
export function formatPoemText(poem) {
  if (!poem || typeof poem.waka_display !== "string" || !poem.waka_display.trim()) {
    throw new Error("Poem must have a non-empty waka_display");
  }
  const kotobagaki = (poem.kotobagaki ?? "").trim();
  const author = (poem.author ?? "").trim();
  const attribution = author
    ? `— ${author}（玉葉和歌集・${poem.category}・#${poem.number}）`
    : `— 玉葉和歌集・${poem.category}・#${poem.number}`;

  const lines = [];
  if (kotobagaki.length > 0) {
    lines.push(kotobagaki);
  }
  lines.push(poem.waka_display);
  lines.push(attribution);
  return lines.join("\n");
}

/**
 * Format a left note (左注) reply post.
 * @param {string} notesText
 * @returns {string}
 */
export function formatNotesText(notesText) {
  const cleaned = (notesText ?? "").trim();
  if (!cleaned) {
    throw new Error("notesText must not be empty");
  }
  return `【左注】${cleaned}`;
}

/**
 * Format a complete post thread (main post + optional reply poem or left note)
 * and validate every post's grapheme length.
 * @param {{ poem: object, replyPoem?: object | null }} selection
 * @returns {{ mainText: string, replyText: string | null, posts: string[] }}
 */
export function formatThreadPosts({ poem, replyPoem = null }) {
  const mainText = formatPoemText(poem);
  assertPostLength(mainText);

  const posts = [mainText];
  let replyText = null;

  if (replyPoem) {
    replyText = formatPoemText(replyPoem);
    assertPostLength(replyText);
    posts.push(replyText);
  } else if (poem.notes_text && String(poem.notes_text).trim().length > 0) {
    replyText = formatNotesText(poem.notes_text);
    assertPostLength(replyText);
    posts.push(replyText);
  }

  return { mainText, replyText, posts };
}
