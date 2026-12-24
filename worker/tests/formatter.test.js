import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { fileURLToPath } from "node:url";
import {
  MAX_BSKY_GRAPHEMES,
  assertPostLength,
  countGraphemes,
  formatNotesText,
  formatPoemText,
  formatThreadPosts,
} from "../src/formatter.js";

test("formatPoemText formats standard poem with kotobagaki and author (no hashtags)", () => {
  const text = formatPoemText({
    number: 1,
    category: "春歌上",
    author: "紀貫之",
    kotobagaki: "春たつ日よめる",
    waka_display: "今日にあけて 昨日ににぬは みな人の 心に春の 立にけらしな",
  });
  assert.equal(
    text,
    [
      "春たつ日よめる",
      "今日にあけて 昨日ににぬは みな人の 心に春の 立にけらしな",
      "— 紀貫之（玉葉和歌集・春歌上・#1）",
    ].join("\n")
  );
  assert.equal(text.includes("#玉葉"), false);
});

test("formatPoemText omits first line when kotobagaki is empty and omits author when blank", () => {
  const text = formatPoemText({
    number: 2618,
    category: "釈教歌",
    author: "",
    kotobagaki: "",
    waka_display:
      "いせの海の 清きなきさは さもあらはあれ 我はにこれる 水にやとらん",
  });
  assert.equal(
    text,
    [
      "いせの海の 清きなきさは さもあらはあれ 我はにこれる 水にやとらん",
      "— 玉葉和歌集・釈教歌・#2618",
    ].join("\n")
  );
});

test("formatThreadPosts builds reply poem thread for exchange pair", () => {
  const formatted = formatThreadPosts({
    poem: {
      number: 50,
      category: "春歌上",
      author: "前参議経盛",
      kotobagaki: "按察使公通家にて人々に鶯歌よませけるを聞て、よみてつかはしける",
      waka_display: "春霞 たちへたつれと 鶯の 声はかくれぬ 物としらすや",
      notes_text: null,
    },
    replyPoem: {
      number: 51,
      category: "春歌上",
      author: "按察使公通",
      kotobagaki: "返し",
      waka_display: "はるかすみ へたてぬ物を 鶯の こゑするかたを なとか問こぬ",
      notes_text: null,
    },
  });
  assert.equal(formatted.posts.length, 2);
  assert.equal(formatted.posts[0], formatted.mainText);
  assert.equal(formatted.posts[1], formatted.replyText);
  assert.match(formatted.replyText, /^返し\n/);
  assert.match(formatted.replyText, /— 按察使公通（玉葉和歌集・春歌上・#51）$/);
});

test("formatThreadPosts builds left-note reply for notes_text poem", () => {
  const formatted = formatThreadPosts({
    poem: {
      number: 2618,
      category: "釈教歌",
      author: "",
      kotobagaki: "",
      waka_display:
        "いせの海の 清きなきさは さもあらはあれ 我はにこれる 水にやとらん",
      notes_text: "これは、善光寺阿弥陀如来の御歌となん",
    },
    replyPoem: null,
  });
  assert.equal(formatted.posts.length, 2);
  assert.equal(
    formatted.replyText,
    formatNotesText("これは、善光寺阿弥陀如来の御歌となん")
  );
  assert.equal(formatted.replyText, "【左注】これは、善光寺阿弥陀如来の御歌となん");
});

test("countGraphemes and assertPostLength enforce 300-grapheme limit accurately", () => {
  // Combining marks / emoji count as single grapheme clusters
  assert.equal(countGraphemes("あ\u3099"), 1);
  assert.equal(countGraphemes("👨‍👩‍👧‍👦"), 1);
  assert.equal(assertPostLength("あ".repeat(300)), 300);
  assert.throws(() => assertPostLength("あ".repeat(301)), RangeError);
  assert.throws(() => assertPostLength(""), Error);
});

test("all 2,800 poems and all 29 left notes in gyokuyoshu_clean.json fit within 300 graphemes", () => {
  const cleanPath = fileURLToPath(
    new URL("../../data/gyokuyoshu_clean.json", import.meta.url)
  );
  const poems = JSON.parse(readFileSync(cleanPath, "utf8"));
  const byNumber = new Map(poems.map((p) => [p.number, p]));

  assert.equal(poems.length, 2800);
  let maxGraphemes = 0;
  for (const poem of poems) {
    if (!poem.is_selectable) {
      continue;
    }
    const replyNum = poem.reply_children?.[0] ?? null;
    const replyPoem = replyNum !== null ? byNumber.get(replyNum) : null;
    const formatted = formatThreadPosts({ poem, replyPoem });
    for (const postText of formatted.posts) {
      const g = countGraphemes(postText);
      assert.ok(
        g <= MAX_BSKY_GRAPHEMES,
        `Poem #${poem.number} exceeded 300 graphemes (${g})`
      );
      if (g > maxGraphemes) {
        maxGraphemes = g;
      }
    }
  }
  assert.ok(maxGraphemes > 0 && maxGraphemes <= MAX_BSKY_GRAPHEMES);
});
