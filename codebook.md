# Codebook v2: Provider Signals

**Version 2** (November 24, 2026), revised November 25, November 28 and December 8, 2026. Version 1: November 11, 2026.

**Revision policy.** Each new rule is added under Revisions with its date. Rules already applied are never changed silently: when a rule changes, the bios already labeled are recoded, and the recode is recorded under Revisions.

## What you label

Labels apply to the `text` column only: the personal statement plus the provider's own notes from other sections of the profile. Checkboxes are ignored, and nothing is inferred from the provider's name, photo, credentials or location. Each bio receives three independent 0/1 labels, one per signal.

## The three signals

Each signal has a definition, followed by examples coded 1 and examples coded 0. A note code in parentheses goes in `notes` when that example applies.

### `lgbtq_affirming`

**1** when the text names LGBTQ+ people or identities as people the provider serves, specializes in or affirms; names sexual orientation or gender among the kinds of clients the provider welcomes; or states the provider's own LGBTQ+ identity. Every bio coded 1 for `trans_specific` is also coded 1 here, because trans people are part of LGBTQ+.

Coded 1:

- "I am an LGBTQ+ affirming therapist"
- "I work with gay and lesbian couples" / "same-sex couples"
- "…teens, couples, and LGBTQ+ individuals" (named in a list of clients)
- A diversity or welcome list that names sexual orientation or gender: "people of every race, ethnicity, and sexual orientation", "All racial and gender identities welcome", "partners of all genders" (also `trans_specific` = 1 when gender is named)
- A nondiscrimination statement that names sexual orientation or gender: "I do not discriminate based on ethnicity, religion, disability, sexual orientation…" (note `generic-discrim`)
- The provider's own identity: "As a queer therapist", "as a member of the LGBTQIA community" (note `provider-identity`)

Coded 0:

- "All are welcome" / "an inclusive space" / "affirming of all identities", with no orientation or gender named (note `generic-welcome`)
- "Clients from all walks of life" / "diverse populations" / "culturally sensitive", with no orientation or gender named (note `generic-diversity`)
- "Identity issues" / "exploring their identities", with no orientation or gender named (note `generic-identity`)
- "Sexuality" alone as a specialty or focus area: "I specialize in anxiety, trauma, sexuality" (note `generic-sexuality`)
- Gender named only in a general statement about who can be affected, not about the clients the provider welcomes or serves: "anyone can struggle with their mental health, regardless of gender or age"

### `trans_specific`

**1** when the text names transgender, nonbinary or gender-diverse people; gender-affirming services (e.g., support letters for hormones or surgery, gender dysphoria, transition); gender identity as a focus of treatment; gender in a diversity or welcome list; or the provider's own trans or nonbinary identity.

Coded 1:

- "gender-affirming care for transgender and nonbinary clients"
- "I write letters of support for gender-affirming surgery"
- "gender-diverse, queer, and poly clients"
- "gender identity issues" in a list of concerns treated
- Gender named in a diversity or welcome list, in any wording: "all gender identities", "people of all genders", "diversity of sexual orientation, gender and ethnicity"
- Gender named only as one source of struggle: "identity struggles, such as those related to race, culture, or gender" (note `gender-vague`)
- The provider's own identity: "As a queer and non-binary person" (note `provider-identity`)

Coded 0:

- An acronym alone: "LGBTQ community", "LGBTQI2S+" (`lgbtq_affirming` = 1)
- Pronouns listed in the text on their own, e.g. "(she/her)"
- "life transitions" (not gender transition)
- Gender named only in a general statement about who can be affected, not about the clients the provider welcomes or serves: "anyone can struggle with their mental health, regardless of gender or age"

### `sliding_scale`

**1** when the provider offers reduced or adjustable fees based on a client's situation.

Coded 1:

- "I offer a sliding scale" / "reduced-fee slots" / "pro bono" / "income-based rates"
- An explicitly discounted rate for self-pay clients: "we offer a discounted rate for self-pay clients", "reduced rate slots available as well for self-pay clients"
- An offer to negotiate the fee for a client who can't pay it: "We might be able to reach a rate that works for both of us"

Coded 0:

- "I am happy to work with you to keep therapy affordable", with no reduction offered (note `generic-afford`)
- "Affordable therapy" as a slogan, or "lower rates for all therapy services", with no reduction tied to the client (note `generic-afford`)
- Accepting insurance, superbills, self-pay or cash; free consultations; or a payment plan, with no reduction
- A sliding scale or reduced fee offered only through another clinician in the practice (an associate, assistant or intern), not by this provider
- "I do not offer a sliding scale" (General rule 1)

## General rules

1. **Negation and past tense.** "I no longer offer…" or "I do not work with…" → 0.
2. **Training counts if it signals service.** "I am trained in gender-affirming care" → 1. A credential named with no client population ("member of [organization]") → 0.
3. **Rationales.** Every 1 gets the shortest exact phrase from the text that justifies it, in `rationale_<signal>`, copied word for word with no ellipses or paraphrase. Several pieces are separated with ` | `. Every 0 gets `N/A`.
4. **Uncertain cases.** Deliberation stops at about 30 seconds. The label is the best call, and `notes` gets `unsure`.
5. **Notes format.** `tag : "exact quote from the text"`. Several tags are separated with `; `, and several quotes for one tag with ` | `. `notes` stays blank when there is nothing to note.
6. **Note codes.** Only the codes below are used. Uses are counted across batches 1 and 2 after the November 24 recode.

| Code | Applies when the text… | Effect on labels | Uses |
|---|---|---|---|
| `generic-diversity` | names diversity of clients without naming sexual orientation or gender ("all walks of life", "diverse populations") | none (0 unless other evidence) | 18 |
| `generic-identity` | mentions identity without naming sexual orientation or gender ("identity issues") | none | 14 |
| `generic-afford` | promises affordability without offering a reduction ("keep therapy affordable") | `sliding_scale` = 0 | 12 |
| `provider-identity` | states the provider's own LGBTQ+ identity | `lgbtq_affirming` = 1; also `trans_specific` = 1 if trans or nonbinary | 10 |
| `generic-welcome` | welcomes everyone without naming a group ("all are welcome") | none | 8 |
| `faith-based` | offers faith-based or Christian counseling | none (tracked, not a label) | 7 |
| `generic-sexuality` | lists "sexuality" alone as a specialty or focus area | `lgbtq_affirming` = 0 | 3 |
| `generic-discrim` | makes a nondiscrimination statement ("I do not discriminate based on…") | `lgbtq_affirming` = 1 if it names sexual orientation or gender; `trans_specific` = 1 if it names gender | 1 |
| `gender-vague` | names gender only as one source of struggle, not as clients served | `lgbtq_affirming` = 1, `trans_specific` = 1 | 1 |
| `unsure` | leaves the label uncertain; the label is the best call | none | 1 |

## Consistency check (planned)

Two weeks after the first pass, 100 random bios are relabeled without reference to the first labels, and Cohen's κ is computed for each signal. Where the two passes disagree, the rule needs sharpening. Not completed for the course project.

## Revisions

### November 12, 2026

An acronym alone ("LGBTQ community," "LGBTQI2S+") → `lgbtq_affirming` = 1 but `trans_specific` = 0. `trans_specific` requires trans, nonbinary or gender-diverse people named explicitly, or gender identity as a focus of treatment.

### November 24, 2026 (version 2)

Batches 1 and 2 were recoded to follow every rule below. Each changed cell is logged in `batch1_changes_v2.csv` and `batch2_changes_v4.csv`.

1. **Diversity and welcome lists.** A list of clients welcomed or served that names sexual orientation or gender → `lgbtq_affirming` = 1. Version 1 already coded "all sexual orientations and gender identities" as 1 (note `nondiscrim`); this extends it to any list naming either dimension, with no note.
2. **Gender in those lists.** Any gender wording in such a list ("all gender identities," "genders," "gender") → `trans_specific` = 1. Reverses version 1, which coded "all gender identities" with no trans people named as 0 (note `GI-generic`).
3. **Provider identity.** The provider's own LGBTQ+ identity → `lgbtq_affirming` = 1; their own trans or nonbinary identity → `trans_specific` = 1. New.
4. **Sexuality alone.** "Sexuality" as a specialty or focus area, with no orientation or LGBTQ+ group named → `lgbtq_affirming` = 0, note `generic-sexuality`. New.
5. **Affordability promises.** "I am happy to work with you to keep therapy affordable" with no reduction offered → `sliding_scale` = 0, note `generic-afford`. Reverses version 1, which coded it 1. Ten of the eleven bios that used this wording without offering a reduction had already been coded 0. Bios that also state a sliding scale ("I also offer a sliding scale … to keep therapy as affordable as possible") stay 1.
6. **Self-pay discounts.** An explicitly discounted rate for self-pay clients → `sliding_scale` = 1. Already applied in both batches; written down here.
7. **Trans implies LGBTQ.** Three batch 1 bios were coded `trans_specific` = 1 but `lgbtq_affirming` = 0 (two for "gender identity issues," one `gender-vague`); `lgbtq_affirming` was corrected to 1 under the existing rule.
8. **Rationales and notes.** Rationale format made explicit (shortest exact phrase, no ellipses, ` | ` between pieces, `N/A` for 0s) and a notes format added (`tag : "quote"`).
9. **Note codes.** Replaced the version 1 list with the codes actually used in batches 1 and 2. Retired, never used: `nondiscrim` (its role is now covered by rule 1 and `generic-discrim`), `GI-generic` (reversed by rule 2), `afford-vague` (used as `generic-afford`), `pronouns`, `negated`, `traditional-values`. Added from practice: `generic-diversity`, `generic-identity`, `generic-afford`, `provider-identity`, `faith-based`, `generic-sexuality`, `generic-discrim`, `gender-vague`. Misspelled tags were corrected (`genric-afford`, `general-diversity`).

**Positives after the recode:** batch 1 (100 bios) 32 LGBTQ, 22 trans, 20 sliding scale; batch 2 (200 bios) 71, 41, 47; combined (300) 103, 63, 67.

### November 25, 2026 (label audit)

After the first comparison of the dictionary, TF-IDF and LLM, every label in batches 1 and 2 was rechecked against two rules, across all 300 bios rather than only where a model disagreed: each `trans_specific` = 1 whose rationale had no trans or gender wording, and each `sliding_scale` = 0 whose text mentions a sliding scale. Each changed cell is logged in `label_audit_nov25.csv`.

1. **Acronym alone.** Three bios coded `trans_specific` = 1 on an LGBTQ+ acronym alone, with no trans or gender wording anywhere in the text → 0, under the November 12 rule (`lgbtq_affirming` stays 1).
2. **Provider identity.** One bio coded `trans_specific` = 1 on an acronym also states the provider's own trans and nonbinary identity. The label stays 1; the rationale now quotes that statement, and note `provider-identity` was added.
3. **Stated sliding scale.** One bio coded `sliding_scale` = 0 says the provider sees some clients on a sliding scale → 1.
4. **Another clinician's sliding scale.** New rule: a sliding scale or reduced fee offered only through another clinician in the practice, not by this provider → 0. One batch 2 bio; it was already coded 0, so no change.

**Positives after the audit:** batch 1 32 LGBTQ, 19 trans, 20 sliding scale; batch 2 71, 41, 48; combined 103, 60, 68.

### November 28, 2026 (batch 3)

Before any model was run on batch 3, every batch 3 label was checked against the codebook with the same method as the November 25 audit: a search of all 150 bios for each rule's key words. The corrections apply existing rules:

1. **Format.** Two fixes: a rationale in the wrong column, and notes separated with ` | ` instead of `; `.
2. **Typo.** One `lgbtq_affirming` label 0 → 1.
3. **Gender in a welcome list or as a concern treated.** Four bios `trans_specific` 0 → 1; two of them also `lgbtq_affirming` 0 → 1, with their `generic-welcome` notes removed.
4. **Sliding scale.** Two labels: an offer of a reduced fee 0 → 1, and a price with no reduction 1 → 0.
5. **New clarification.** Gender named only in a general statement about who can be affected, not about the clients the provider welcomes or serves → 0. One batch 3 bio, already coded 0.

**Positives in batch 3 after the check:** 36 LGBTQ, 8 trans, 19 sliding scale.

### December 8, 2026 (format only)

Reformatted for consistency: each signal lists its examples coded 1, then those coded 0; instructions are written without second person; every revision follows one format. No rule or label changed. The LLM runs used the codebook at git tag `llm-frozen`, before the November 28 clarification.
