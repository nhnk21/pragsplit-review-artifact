# PragSplit Annotation Rubric and Boundary Guidelines

This document specifies the operational decision boundaries used to annotate the six binary
pragmatic markers (`implicit`, `sarcasm`, `irony`, `idiom`, `code_switch`, `mocking`),
three-way intended polarity (`negative`, `neutral`, `positive`), and human cue-span offsets.
To comply with upstream dataset licensing, this rubric contains zero raw restricted comment
texts and zero Vietnamese diacritics; all examples below are schematic English equivalents or
ASCII-only loanword policy illustrations.

## 1. Functional Partition of the Six Pragmatic Heads

The six pragmatic labels are non-exclusive (multi-label) and fall into two functional families:

1. **Evaluative discourse heads (`Eval-4`: `implicit`, `sarcasm`, `irony`, `mocking`):**
   Require discourse-level or affective inference about speaker attitude, pragmatic intent, or
   polarity inversion beyond surface lexical cues.
2. **Token-local lexical heads (`Lex-2`: `idiom`, `code_switch`):**
   Anchored primarily to localized multi-word figurative expressions or cross-lingual lexical
   insertions detectable from token/phrase evidence.

## 2. Per-Head Decision Boundaries

### 2.1 `implicit` (Implicit Polarity / Indirect Evaluation)
- **Mark positive (`1`)** when the comment conveys a clear positive or negative stance without
  using explicit sentiment words (for example, reporting an obviously undesirable outcome,
  rhetorical understatement, or indirect praise/criticism whose polarity must be inferred from
  world knowledge or event consequence).
- **Mark negative (`0`)** when polarity is expressed directly via explicit evaluative adjectives,
  verbs, or slurs, or when the utterance is purely factual/neutral with no implied stance.

### 2.2 `sarcasm` (Biting / Targeted Polarity Reversal)
- **Mark positive (`1`)** when surface-positive or ostensibly polite phrasing is used specifically
  to criticize, belittle, or express contempt toward a target (person, product, group, or event),
  inverting literal polarity.
- **Boundary vs. `irony`:** Sarcasm carries a sharper evaluative/critical sting directed at a
  target, whereas situational or mild verbal irony may lack a hostile target. Both may co-occur
  when an ironic contrast is used to criticize a target.

### 2.3 `irony` (Incongruity / Contrast Between Expectation and Reality)
- **Mark positive (`1`)** when the comment highlights a contradiction between literal wording and
  intended meaning, or between expected and actual outcomes (verbal or situational incongruity).
- **Mark negative (`0`)** for plain literal complaints, straight factual contradictions without
  pragmatic framing, or purely literal exaggerations with no incongruity.

### 2.4 `mocking` (Ridicule, Taunting, or Derisive Mimicry)
- **Mark positive (`1`)** when the speaker ridicules, taunts, belittles, or mimics a target
  through derisive tone, hyperbolic caricature, condescending address, or teasing laughter cues.
- **Boundary vs. `sarcasm`:** Direct blunt ridicule without surface-positive polarity reversal is
  labeled `mocking=1, sarcasm=0`. Surface-positive praise used to ridicule a target is labeled
  `mocking=1, sarcasm=1`. Plain anger or profanity without ridicule/taunting is `mocking=0`.

### 2.5 `idiom` (Fixed Figurative Expressions, Proverbs, and Non-Compositional Slang Phrases)
- **Mark positive (`1`)** when the comment contains a conventionalized multi-word idiom,
  four-syllable proverb/chengyu-style expression, or fixed figurative expression whose meaning
  cannot be derived strictly from literal composition of individual words.
- **Borderline idiom exclusion policy (`0`):**
  - Exclude dead metaphors or single-word lexicalized verbs/adjectives that have become standard
    dictionary senses with no figurative multi-word frame.
  - Exclude plain literal collocations, ordinary intensifiers, and standard discourse particles.
  - Include novel spelling/abbreviated social-media variants of recognized multi-word idioms when
    the non-compositional figurative phrase remains clearly identifiable.

### 2.6 `code_switch` (Intentional Cross-Lingual Insertion or Alternation)
- **Mark positive (`1`)** when the speaker inserts non-Vietnamese lexical items, phrases, or
  clauses (most commonly English, occasionally French/Japanese/Korean romanized tokens) into a
  Vietnamese matrix utterance for stylistic, expressive, domain-specific, or bilingual effect
  (for example, evaluative adjectives, discourse phrases, slang verbs, or bilingual clauses).
- **Conventionalized loanword exclusion policy (`0`):**
  - Exclude fully assimilated everyday loanwords and ubiquitous technical/platform nouns that
    function as default Vietnamese vocabulary with no active bilingual switching intent, such as
    `"OK"`, `"ok"`, `"WiFi"`, `"wifi"`, `"video"`, `"clip"`, `"comment"`, `"like"`, `"share"`,
    `"app"`, `"web"`, `"game"`, `"shop"`, `"ship"`, `"sale"`, `"fan"`, `"idol"`, `"live"`,
    `"inbox"`, `"email"`, `"online"`, `"offline"`, `"link"`, `"admin"`, `"post"`, `"page"`,
    `"status"`, `"story"`, `"trend"`, `"check"`, `"combo"`, `"menu"`, `"bill"`, `"review"`,
    brand names, proper nouns, URLs, and platform handles.
  - Mark positive (`1`) when foreign tokens go beyond these assimilated defaults (e.g., non-core
    English predicates/adjectives, multi-word English clauses, or expressive cross-lingual slang).

## 3. Intended Polarity, Standalone Clarity, and Cue-Span Policy

- **Intended polarity (`negative`, `neutral`, `positive`):** Always label the speaker's *intended*
  pragmatic stance rather than literal surface wording (e.g., sarcastic surface praise criticizing
  a service is labeled `negative`).
- **Standalone-vs-context policy:** Comments are annotated standalone without parent threads.
  Annotators mark a pragmatic label positive only when linguistic or pragmatic evidence inside
  the comment itself supports the label; genuinely context-starved short replies (common under
  15 words) default to conservative `0` for uncertain pragmatic labels rather than guessing
  unobserved thread context.
- **Human cue-span offsets (`[start, end)`):** Recorded as exact integer character offsets over
  the minimal contiguous token span(s) that trigger any positive pragmatic marker. Training-split
  cue spans are used strictly as auxiliary training supervision in PragSplit (`+Cue`); test-split
  cue spans are held out strictly for post-hoc token-attribution faithfulness evaluation and are
  never passed as model input.

## 4. Annotation and Adjudication Workflow

- **Dual independent annotation:** In-domain splits were annotated independently by two trained
  native Vietnamese annotators following this rubric, with structured adjudication for
  disagreements (`v1/test`, `n=2,106`: exact 6-head pragmatic agreement `86.3%`, intended
  polarity agreement `93.6%`).
- **Cross-platform blind spot-check (`H6`, `n=50` stratified: 25 random + 25 challenge):**
  Independent blind re-annotation achieved `98.0%` polarity agreement (`Cohen's kappa = 0.966`),
  `76.0%` any-pragmatic agreement (`kappa = 0.516`), and `84.0%` standalone clarity (`44.4%` for
  short comments `<=15` words, `86.4%` for `16-30` words, `100.0%` for `>30` words).
