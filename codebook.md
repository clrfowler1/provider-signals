# Codebook v1: Provider Signals

Version 1, November 11, 2026. Revise as you label: add each new rule under **Revisions** with the date. Don't silently change rules you've already applied.

## What you label

Label the `text` column only: the personal statement plus the provider's own notes from other sections of the profile. Ignore the checkboxes, and don't guess from the provider's name, photo, credentials or location. Each bio gets three independent 0/1 labels.

## The three signals

### `lgbtq_affirming`

**1** when the text names LGBTQ+ people or identities as people the provider serves, specializes in or affirms.

-   "I am an LGBTQ+ affirming therapist" → 1
-   "I work with gay and lesbian couples" / "same-sex couples" → 1
-   "…teens, couples, and LGBTQ+ individuals" (named in a list of clients) → 1
-   "I welcome clients of all sexual orientations and gender identities" → 1 (the dimensions are named explicitly); note `nondiscrim`
-   "All are welcome" / "an inclusive space" / "affirming of all identities" (no LGBTQ identity named) → 0; note `generic-welcome`
-   Any bio coded 1 for `trans_specific` → also 1 here (trans people are part of LGBTQ+)

### `trans_specific`

**1** when the text names transgender, nonbinary or gender-diverse people, or gender-affirming services (e.g., support letters for hormones or surgery, gender dysphoria, transition).

-   "gender-affirming care for transgender and nonbinary clients" → 1
-   "I write letters of support for gender-affirming surgery" → 1
-   "gender-diverse, queer, and poly clients" → 1
-   "all gender identities" with no trans or nonbinary people named → 0; note `GI-generic`
-   Pronouns listed in the text, e.g. "(she/her)", on their own → 0; note `pronouns`
-   "life transitions" → 0 (not gender transition)

### `sliding_scale`

**1** when the provider offers reduced or adjustable fees based on a client's situation.

-   "I offer a sliding scale" / "reduced-fee slots" / "pro bono" / "income-based rates" → 1
-   "I am happy to work with you to keep therapy affordable" → 1 (fee flexibility tied to the client)
-   "Affordable therapy" as a slogan, with no flexibility offered → 0; note `afford-vague`
-   Accepting insurance, superbills, free consultations, or a payment plan with no reduction → 0
-   "I do not offer a sliding scale" → 0; note `negated`

## General rules

1. **Negation and past tense.** "I no longer offer…" or "I do not work with…" → 0.
2. **Training counts if it signals service.** "I am trained in gender-affirming care" → 1. A credential named with no client population ("member of [organization]") → 0, and note it.
3. **Rationales.** For every 1, paste the shortest sentence or clause that justifies it into `rationale_<signal>`. If several qualify, use the clearest and separate any extras with `|`.
4. **Unsure?** Don't deliberate for more than about 30 seconds. Make your best call and add `unsure` to `notes`.
5. **Notes codes** (separate several with commas): `generic-welcome`, `nondiscrim`, `GI-generic`, `pronouns`, `afford-vague`, `negated`, `traditional-values` (e.g., "traditional family values"; not a label, but worth tracking), `unsure`.

## Consistency check (later)

Two weeks after the first pass, relabel 100 random bios without looking at the first labels, then compute Cohen's κ for each signal. Where the two passes disagree, the rule needs sharpening.

## Revisions

November 12: An acronym alone ("LGBTQ community," "LGBTQI2S+") → lgbtq_affirming = 1 but trans_specific = 0. Trans-specific needs trans, nonbinary or gender-diverse people named explicitly, or gender identity as a focus of treatment.
