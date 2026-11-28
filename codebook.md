# Codebook v2: Provider Signals

Version 2, November 24, 2026, revised November 25 and November 28 (version 1: November 11, 2026). Revise as you label: add each new rule under **Revisions** with the date. Don't silently change rules you've already applied; when a rule changes, recode the bios already labeled and say so under Revisions.

## What you label

Label the `text` column only: the personal statement plus the provider's own notes from other sections of the profile. Ignore the checkboxes, and don't guess from the provider's name, photo, credentials or location. Each bio gets three independent 0/1 labels.

## The three signals

### `lgbtq_affirming`

**1** when the text names LGBTQ+ people or identities as people the provider serves, specializes in or affirms; names sexual orientation or gender among the kinds of clients the provider welcomes; or states the provider's own LGBTQ+ identity.

-   "I am an LGBTQ+ affirming therapist" → 1
-   "I work with gay and lesbian couples" / "same-sex couples" → 1
-   "…teens, couples, and LGBTQ+ individuals" (named in a list of clients) → 1
-   A diversity or welcome list that names sexual orientation or gender: "people of every race, ethnicity, and sexual orientation", "All racial and gender identities welcome", "partners of all genders" → 1 (and `trans_specific` = 1 when gender is named)
-   A nondiscrimination statement that names sexual orientation or gender: "I do not discriminate based on ethnicity, religion, disability, sexual orientation…" → 1; note `generic-discrim`
-   The provider's own identity: "As a queer therapist", "as a member of the LGBTQIA community" → 1; note `provider-identity`
-   "All are welcome" / "an inclusive space" / "affirming of all identities" (no orientation or gender named) → 0; note `generic-welcome`
-   "Clients from all walks of life" / "diverse populations" / "culturally sensitive" (no orientation or gender named) → 0; note `generic-diversity`
-  Gender named only in a general statement about who can be affected, not about the clients the provider welcomes or serves ("anyone can struggle with their mental health, regardless of gender or age") → 0
-   "Identity issues" / "exploring their identities" (no orientation or gender named) → 0; note `generic-identity`
-   "Sexuality" alone as a specialty or focus area ("I specialize in anxiety, trauma, sexuality") → 0; note `generic-sexuality`
-   Any bio coded 1 for `trans_specific` → also 1 here (trans people are part of LGBTQ+)

### `trans_specific`

**1** when the text names transgender, nonbinary or gender-diverse people; gender-affirming services (e.g., support letters for hormones or surgery, gender dysphoria, transition); gender identity as a focus of treatment; gender in a diversity or welcome list; or the provider's own trans or nonbinary identity.

-   "gender-affirming care for transgender and nonbinary clients" → 1
-   "I write letters of support for gender-affirming surgery" → 1
-   "gender-diverse, queer, and poly clients" → 1
-   "gender identity issues" in a list of concerns treated → 1
-  Gender named only in a general statement about who can be affected, not about the clients the provider welcomes or serves ("anyone can struggle with their mental health, regardless of gender or age") → 0
-   Gender named in a diversity or welcome list, in any wording: "all gender identities", "people of all genders", "diversity of sexual orientation, gender and ethnicity" → 1
-   Gender named only as one source of struggle: "identity struggles, such as those related to race, culture, or gender" → 1; note `gender-vague`
-   The provider's own identity: "As a queer and non-binary person" → 1; note `provider-identity`
-   An acronym alone ("LGBTQ community," "LGBTQI2S+") → 0 (`lgbtq_affirming` = 1)
-   Pronouns listed in the text, e.g. "(she/her)", on their own → 0
-   "life transitions" → 0 (not gender transition)

### `sliding_scale`

**1** when the provider offers reduced or adjustable fees based on a client's situation.

-   "I offer a sliding scale" / "reduced-fee slots" / "pro bono" / "income-based rates" → 1
-   An explicitly discounted rate for self-pay clients: "we offer a discounted rate for self-pay clients", "reduced rate slots available as well for self-pay clients" → 1
-   An offer to negotiate the fee for a client who can't pay it: "We might be able to reach a rate that works for both of us" → 1
-   "I am happy to work with you to keep therapy affordable", with no reduction offered → 0; note `generic-afford`
-   "Affordable therapy" as a slogan, or "lower rates for all therapy services" with no reduction tied to the client → 0; note `generic-afford`
-   Accepting insurance, superbills, self-pay or cash, free consultations, or a payment plan with no reduction → 0
-   A sliding scale or reduced fee offered only through another clinician in the practice (an associate, assistant or intern), not by this provider → 0
-   "I do not offer a sliding scale" → 0

## General rules

1. **Negation and past tense.** "I no longer offer…" or "I do not work with…" → 0.
2. **Training counts if it signals service.** "I am trained in gender-affirming care" → 1. A credential named with no client population ("member of [organization]") → 0.
3. **Rationales.** For every 1, paste the shortest exact phrase from the text that justifies it into `rationale_<signal>`: copied word for word, with no ellipses or paraphrase. If several pieces are needed, separate them with ` | `. For every 0, write `N/A`.
4. **Unsure?** Don't deliberate for more than about 30 seconds. Make your best call and add `unsure` to `notes`.
5. **Notes format.** `tag : "exact quote from the text"`. Separate several tags with `; ` and several quotes for one tag with ` | `. Leave `notes` blank when there is nothing to note.
6. **Note codes.** Use only these. Uses are counted across batches 1 and 2 after the November 24 recode.

| Code | Use it when the text… | Effect on labels | Uses |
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
| `unsure` | made you unsure; the label is your best call | none | 1 |

## Consistency check (later)

Two weeks after the first pass, relabel 100 random bios without looking at the first labels, then compute Cohen's κ for each signal. Where the two passes disagree, the rule needs sharpening.

## Revisions

November 12: An acronym alone ("LGBTQ community," "LGBTQI2S+") → lgbtq_affirming = 1 but trans_specific = 0. Trans-specific needs trans, nonbinary or gender-diverse people named explicitly, or gender identity as a focus of treatment.

November 24 (version 2). Batches 1 and 2 were recoded to follow every rule below; each changed cell is logged in `batch1_changes_v2.csv` and `batch2_changes_v4.csv`.

1. **Diversity and welcome lists.** A list of clients welcomed or served that names sexual orientation or gender → lgbtq_affirming = 1. Version 1 already coded "all sexual orientations and gender identities" as 1 (note `nondiscrim`); this extends it to any list naming either dimension, with no note.
2. **Gender in those lists.** Any gender wording in such a list ("all gender identities," "genders," "gender") → trans_specific = 1. Reverses version 1, which coded "all gender identities" with no trans people named as 0 (note `GI-generic`).
3. **Provider identity.** The provider's own LGBTQ+ identity → lgbtq_affirming = 1; their own trans or nonbinary identity → trans_specific = 1. New.
4. **Sexuality alone.** "Sexuality" as a specialty or focus area, with no orientation or LGBTQ+ group named → lgbtq_affirming = 0, note `generic-sexuality`. New.
5. **Affordability promises.** "I am happy to work with you to keep therapy affordable" with no reduction offered → sliding_scale = 0, note `generic-afford`. Reverses version 1, which coded it 1. Ten of the eleven bios that used this wording without offering a reduction had already been coded 0. Bios that also state a sliding scale ("I also offer a sliding scale … to keep therapy as affordable as possible") stay 1.
6. **Self-pay discounts.** An explicitly discounted rate for self-pay clients → sliding_scale = 1. Already applied in both batches; written down here.
7. **Trans implies LGBTQ.** Three batch 1 bios were coded trans_specific = 1 but lgbtq_affirming = 0 (two for "gender identity issues," one `gender-vague`); lgbtq_affirming was corrected to 1 under the existing rule.
8. **Rationales and notes.** Rationale format made explicit (shortest exact phrase, no ellipses, ` | ` between pieces, `N/A` for 0s) and a notes format added (`tag : "quote"`).
9. **Note codes.** Replaced the version 1 list with the codes actually used in batches 1 and 2. Retired, never used: `nondiscrim` (its role is now covered by rule 1 and `generic-discrim`), `GI-generic` (reversed by rule 2), `afford-vague` (used as `generic-afford`), `pronouns`, `negated`, `traditional-values`. Added from practice: `generic-diversity`, `generic-identity`, `generic-afford`, `provider-identity`, `faith-based`, `generic-sexuality`, `generic-discrim`, `gender-vague`. Misspelled tags were corrected (`genric-afford`, `general-diversity`).

Positives after the recode: batch 1 (100 bios) 32 LGBTQ, 22 trans, 20 sliding scale; batch 2 (200 bios) 71, 41, 47; combined (300) 103, 63, 67.

November 25 (label audit). After the first comparison of the dictionary, TF-IDF and LLM, every label in batches 1 and 2 was rechecked against two rules, across all 300 bios rather than only where a model disagreed: each `trans_specific` = 1 whose rationale had no trans or gender wording, and each `sliding_scale` = 0 whose text mentions a sliding scale. Each changed cell is logged in `label_audit_nov25.csv`.

1. **Acronym alone.** Three bios coded `trans_specific` = 1 on an LGBTQ+ acronym alone, with no trans or gender wording anywhere in the text → 0, under the November 12 rule (`lgbtq_affirming` stays 1).
2. **Provider identity.** One bio coded `trans_specific` = 1 on an acronym also states the provider's own trans and nonbinary identity. The label stays 1; the rationale now quotes that statement, and note `provider-identity` was added.
3. **Stated sliding scale.** One bio coded `sliding_scale` = 0 says the provider sees some clients on a sliding scale → 1.
4. **Another clinician's sliding scale.** New rule: a sliding scale or reduced fee offered only through another clinician in the practice, not by this provider → 0. One batch 2 bio; it was already coded 0, so no change.

Positives after the audit: batch 1 32 LGBTQ, 19 trans, 20 sliding scale; batch 2 71, 41, 48; combined 103, 60, 68.

November 28 (batch 3). Before any model was run on batch 3, every batch 3 label was checked against the codebook with the same method as the November 25 audit: a search of all 150 bios for each rule's key words. The corrections apply existing rules: two format fixes (a rationale in the wrong column; notes separated with ` | ` instead of `; `), one `lgbtq_affirming` typo (0 → 1), four bios with gender in a welcome list or as a concern treated (`trans_specific` 0 → 1; two of them also `lgbtq_affirming` 0 → 1, with their `generic-welcome` notes removed), and two `sliding_scale` labels (an offer of a reduced fee 0 → 1; a price with no reduction 1 → 0). New clarification: gender named only in a general statement about who can be affected, not about the clients the provider welcomes or serves → 0 (one batch 3 bio, already coded 0).

Positives in batch 3 after the check: 36 LGBTQ, 8 trans, 19 sliding scale.
