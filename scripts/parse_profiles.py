"""Parse the raw Psychology Today HTML pages into one row per provider.

Usage (from the repo folder) :
    python scripts/parse_profiles.py RAW_DIR ~/nlp-data/parsed

Options : --workers for how many files are read at once (default 4), --limit N to parse only the
first N files (for a quick test). Run with --help for the full list.

Inputs and Outputs :
1) RAW_DIR : folder of saved pages (.html) and/or the .zip files Google Drive downloads
    -searched recursively; pages inside zips are read directly
    -pages are named BATCH_POSITION_PROFILEID.html (ex: 12_3_000000.html)

2) OUT_DIR : where profiles.csv, coverage.json and parse_problems.csv go
    -outputs name real providers, so this folder stays outside the repo

How the saved pages are built (checked on the sample files):
-Every file is a full results page with a carousel of 5-7 provider profiles
    -The targetted provider for each page is the panel with id="profileContainer" 
    -I parse only this provider's profile (#profileContainer)

-page <title> starts with the provider's name
    -script checks this against the panel's heading and flags discrepancies

-Within a panel, sections have stable ids: 
    -personal-statement-section, finance-section, specialty-attributes-section, client-focus-attributes-section,
    treatment-approach-attributes-section, qualifications-section, address-section.
    -List fields are de-duplicated when necessary (i.e. when block appear twice for mobile/desktop copies)

"""

import argparse #reads command line options
import hashlib #hashes each bio to spot copies
import json #writes coverage.json
import re   #pattern matching
import sys  
import zipfile  #reads pages straight from Google Drive zips
from concurrent.futures import ProcessPoolExecutor  #parses on many CPU's at once
from pathlib import Path

import pandas as pd
from bs4 import BeautifulSoup, SoupStrainer #SoupStrainer to build only partial pages

#Set of all US state codes + DC to record location of each provider if info available on their page
US_STATES = set(
    "AL AK AZ AR CA CO CT DE DC FL GA HI ID IL IN IA KS KY LA ME MD MA MI MN MS "
    "MO MT NE NV NH NJ NM NY NC ND OH OK OR PA RI SC SD TN TX UT VT VA WA WV WI WY".split()
)

#Psychology Today boilerplate text -> does not count as provider text
PT_BOILERPLATE = re.compile(
    r"^(feel free to ask about qualifications|do these issues align with your needs"
    r"|ask about what different forms of therapy|check fees and, if listed"
    r"|call for a free consultation|take the first step to help)", re.I)

#Psychology Today topic-relavent checkboxes -> these also do not count as provider free response text
#can appear in either Specialties or Communities sections of the profile

LGBTQ_SPECIALTIES = {"lgbtq+", "lesbian", "gay", "bisexual", "queer"}
LGBTQ_COMMUNITIES = {"gay allied", "lesbian allied", "bisexual allied", "queer allied",
                     "intersex allied"}
TRANS_SPECIALTIES = {"transgender", "non-binary", "nonbinary", "gender identity"}
TRANS_COMMUNITIES = {"transgender allied", "non-binary allied"}

#Patterns that appear on every page
FNAME = re.compile(r"(\d+)_(\d+)_(\d+)$") #pulls the three recorded numbers from every file name
SAVED_URL = re.compile(rb"saved from url=\(\d+\)\S*/(\d+)\s*-->")   #pulls the provider ID out of the "saved from url" comment the browser saved in the page (backup if the file name has no ID)
TITLE = re.compile(rb"<title[^>]*>(.*?)</title>", re.S | re.I)  #saves whatever is written in the <title> tag


def clean(s):
    return re.sub(r"\s+", " ", s or "").strip()     #cleans all whitespaces to one space and trims


def norm(s):    #lowercase version of clean(s) to ignore case
    return clean(s).lower()


def uniq(items):    #goes through every item in order, cleans it, keeps only if the lowercase version hasn't been seen yet
    seen, out = set(), []
    for x in items:
        x = clean(x).strip(" ,")
        if x and x.lower() not in seen:
            seen.add(x.lower())
            out.append(x)
    return out


def lines(el):  #takes in all text of HTML element, splits on new lines, cleans, keeps nonempty results
    return [clean(t) for t in el.get_text("\n", strip=True).split("\n") if clean(t)] if el else []


def grouped_attributes(section, title_selector):    #for Specialties and Treatment Approach sections of the profile
    out = {}
    if not section:
        return out
    titles = {clean(h.get_text(" ", strip=True)) for h in section.select(title_selector)}   #collect text of each group heading
    current = None
    for ln in lines(section):   #save text line by line -> new section = new grouping
        if ln in titles:
            current = ln
            out.setdefault(current, [])
        elif current and ln not in {",", "Specialties and Expertise", "Treatment Approach"}:
            out[current].append(ln)
    return {k: uniq(v) for k, v in out.items()}     #de-duplication and returns {group heading: [items]}


def client_focus(section):  #for Client Focus section of profile (Age, Communities, Language, etc)
    out = {}
    if not section:
        return out
    for tile in section.select(".client-focus-tile"):   #This section has many titles with optional descriptions for each
        h = tile.select_one(".client-focus-group-title")
        if not h:
            continue
        group = clean(h.get_text(" ", strip=True))
        items = [d.get_text(" ", strip=True) for d in tile.select(".client-focus-description")]
        out.setdefault(group, [])
        out[group] = uniq(out[group] + items)
    return out  #returns {group: [items]}


_ZIPS = {}  #initialize dictionary from zip path to open ZipFile (reads directly from Google Drive)


def read_source(src):   #(path, None) for stray .html file or (zip_path, member) for page from a zip
    container, member = src
    if member is None:
        return Path(container).read_bytes(), Path(container).name   #read from disk
    zf = _ZIPS.get(container)
    if zf is None:
        zf = _ZIPS[container] = zipfile.ZipFile(container) #open zip if not opened yet
    return zf.read(member), Path(member).name


def list_sources(raw_dir):  #creates list of pages to process
    sources = []
    for p in sorted(Path(raw_dir).rglob("*")):  #takes every folder under RAW_DIR
        suffix = p.suffix.lower()
        if suffix in {".html", ".htm"}:
            sources.append((str(p), None))
        elif suffix == ".zip":
            with zipfile.ZipFile(p) as zf:
                for name in sorted(zf.namelist()):
                    base = Path(name).name
                    if base.lower().endswith((".html", ".htm")) and not base.startswith("._") \
                            and "__MACOSX" not in name:     #filter out Mac-specific files that are not pages
                        sources.append((str(p), name))
    return sources


def parse_page(src):    #turns a saved page into a dict, then it becomes a row in profiles.csv
    raw, fname = read_source(src)
    path = Path(fname)
    m = FNAME.search(path.stem)     #reads page's bytes, then extracts batch, position, and provider ID out of file name
    row = {"file": path.name,
           "batch": m.group(1) if m else "",
           "position": int(m.group(2)) if m else None,
           "provider_id": m.group(3) if m else ""}
    if not row["provider_id"]:  #if no provider ID in file name, get it from URL
        u = SAVED_URL.search(raw[:2000])
        row["provider_id"] = u.group(1).decode() if u else path.stem     
    t = TITLE.search(raw)   #decode <title> from bytes
    page_title = clean(BeautifulSoup(t.group(1), "lxml").get_text()) if t else ""
    row["page_title"] = page_title

    soup = BeautifulSoup(raw, "lxml", parse_only=SoupStrainer(id="profileContainer"))   #parse bytes and store as page_title
    pc = soup.find(id="profileContainer")
    if pc is None:
        row["status"] = "no_profile_panel"
        return row
    for tag in pc(["script", "style", "noscript", "svg"]):
        tag.decompose()

    h1 = pc.select_one("h1.profile-title")      #read provider's name if it fits the general profile format (otherwise NA)
    row["name"] = clean(h1.get_text(" ", strip=True)) if h1 else ""
    if " | Psychology Today" in page_title and row["name"]:
        row["title_matches_panel"] = norm(page_title).startswith(norm(row["name"]))     #check title against panel name to make sure just the name is recorded
    else:
        row["title_matches_panel"] = pd.NA

    suffix = pc.select_one("h2.profile-suffix-heading")     #next line that contains pronouns/credentials -> clean/pattern match and store
    suffix_text = clean(suffix.get_text(" ", strip=True)) if suffix else ""
    ptype = pc.select_one('[data-x="profile-suffix-profile-type"]')
    row["profile_type"] = clean(ptype.get_text(" ", strip=True)) if ptype else ""
    pron = re.search(r"\(([^)]*\b(?:she|he|they|her|him|them|ze|xe)\b[^)]*)\)", suffix_text, re.I)
    row["pronouns"] = clean(pron.group(1)).replace(" ,", ",") if pron else ""
    row["credentials"] = re.sub(r"\([^)]*\)", "", suffix_text).strip(" ,")

    #Here is where the free response bio text we are interested in is stored! 
    bio_el = pc.select_one("#personal-statement-section")   #take the personal statement section, split by lines, drop repeats, rejoin
    paras = uniq(lines(bio_el))
    row["bio"] = "\n".join(paras)
    quotes = uniq(q.get_text(" ", strip=True) for q in pc.select(".quote-container .quote"))
    row["other_statements"] = " || ".join(q for q in quotes if not PT_BOILERPLATE.search(q))       #other free response text, drops repeats and boilerplate text

    #Checkbox Section : Specialties, Treatment Approach, Client Focus (Communities/Other)
    spec = grouped_attributes(pc.select_one("#specialty-attributes-section"), ".attributes-group-title")
    row["top_specialties"] = "; ".join(spec.get("Top Specialties", []))
    row["specialties"] = "; ".join(uniq(spec.get("Top Specialties", []) + spec.get("Expertise", [])))
    treat = grouped_attributes(pc.select_one("#treatment-approach-attributes-section"), ".attributes-group-title")
    row["therapy_types"] = "; ".join(uniq(sum(treat.values(), [])))
    cf = client_focus(pc.select_one("#client-focus-attributes-section"))
    row["communities"] = "; ".join(cf.get("Communities", []))
    row["client_focus_other"] = " | ".join(f"{k}: {', '.join(v)}" for k, v in cf.items() if k != "Communities")

    #Financial Section -> This is where sliding scale text will likely come from
    fin = lines(pc.select_one("#finance-section"))
    row["fees"] = "; ".join(uniq(ln for ln in fin if "$" in ln))    #keep lines containing $ (probably the provider's rates)
    ss = [ln for ln in fin if re.search(r"sliding scale", ln, re.I)]    #searches for direct mentions of sliding scale
    row["sliding_scale_line"] = ss[0] if ss else ""
    row["finances"] = " | ".join(uniq(fin))

    #Provider Location -> finds first address line tht matches the common pattern "City State Zip"
    addr = lines(pc.select_one("#address-section"))
    loc = next((ln for ln in addr if re.search(r",\s*[A-Z]{2}\s+\d{5}", ln)), "")
    lm = re.search(r"^(.*?),\s*([A-Z]{2})\s+(\d{5})", loc)
    row["city"], row["state"], row["zip"] = (lm.group(1), lm.group(2), lm.group(3)) if lm and lm.group(2) in US_STATES else ("", "", "")
    row["online_only"] = int("Available online only" in pc.get_text(" ", strip=True))   #captures if provider only offers online sessions
    phone = pc.select_one("a.phone-number")
    row["phone"] = re.sub(r"\D", "", phone.get_text()) if phone else ""     #captures provider's phone number
    qual = lines(pc.select_one("#qualifications-section"))
    row["license"] = "; ".join(uniq(ln for ln in qual if re.match(r"(Licensed|Prelicense|Supervised|Registered)", ln)))     #captures provider qualifications

    #sets specialty tags to lowercase, then checks if they match with the LGBTQ/Trans patterns defined before (1 for yes, 0 for no)
    spec_l = {s.lower() for s in spec.get("Top Specialties", []) + spec.get("Expertise", [])}
    comm_l = {c.lower() for c in cf.get("Communities", [])}
    row["tag_lgbtq"] = int(bool(spec_l & LGBTQ_SPECIALTIES or comm_l & LGBTQ_COMMUNITIES))
    row["tag_trans"] = int(bool(spec_l & TRANS_SPECIALTIES or comm_l & TRANS_COMMUNITIES))
    row["tag_sliding_scale"] = int(bool(ss))    #1 if sliding scale line was found in profile

    #gets num of words in bio, assigns MD5 hash, returns finsihed row
    row["bio_words"] = len(row["bio"].split())
    row["bio_hash"] = hashlib.md5(norm(row["bio"]).encode()).hexdigest() if row["bio"] else ""
    row["status"] = "ok" if row["bio"] else "no_bio"
    return row


def safe_parse(src):    #runs parse_page on 1 page -> if the page breaks, logs the error and keeps going instead of stopping the whole run
    try:
        return parse_page(src)
    except Exception as e:
        return {"file": Path(src[1] or src[0]).name, "status": f"error: {e!r}"}


#Some provider work in groups with other providers. They may share phone numbers, bios, etc. 
#This puts providers who share a bio or phone number in the same group, so each group stays together in 1 fold (never split across train/test)
def assign_groups(df):      
    parent = {}

    def find(x):    #new provider get their own node for id, bio hash, and phone number
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for _, r in df.iterrows():      #if node already exists, find the root
        node = "id:" + str(r["provider_id"])
        find(node)
        for key, prefix in [("bio_hash", "bio:"), ("phone", "tel:")]:
            if isinstance(r.get(key), str) and r[key]:
                parent[find(node)] = find(prefix + r[key])
    roots = df["provider_id"].map(lambda pid: find("id:" + str(pid)))
    codes = {root: i for i, root in enumerate(sorted(set(roots)))}
    return roots.map(codes)


def main():
    #command line options (two folders, --workers, --limit)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("raw_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=None, help="parse only the first N files (for a quick test)")
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)  #create output folder if needed
    files = list_sources(args.raw_dir)      #list every page, keep only up to --limit N if set
    if not files:
        sys.exit(f"No .html or .zip files under {args.raw_dir}")
    print(f"Found {len(files)} pages" + (f"; parsing the first {args.limit}" if args.limit else ""), flush=True)
    files = files[: args.limit] if args.limit else files

    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:       #parses pages in parallel based on --workers
        for i, r in enumerate(ex.map(safe_parse, files, chunksize=8), 1):       #ex.map = return pages in the same order as files
            rows.append(r)
            if i % 250 == 0:        #print progress every 250 pages
                print(f"  parsed {i}/{len(files)}", flush=True)
    df = pd.DataFrame(rows)     #sort rows
    ok = df["status"].isin(["ok", "no_bio"])
    problems = df[~ok | (df.get("title_matches_panel") == False)]  #keep only ok rows (noqa E712)
    df = df[ok].copy()
    n_dupe_ids = int(df["provider_id"].duplicated().sum())  #drop duplicates, assign groups, writes to profiles.csv
    df = df.drop_duplicates("provider_id", keep="first")
    df["group_id"] = assign_groups(df)
    df.to_csv(out / "profiles.csv", index=False)
    problems.to_csv(out / "parse_problems.csv", index=False)

    #Setup Summary Numbers
    has_bio = df["bio_words"] > 0   #how many bios
    words = df.loc[has_bio, "bio_words"]    #bio word counts
    copies = df[has_bio].groupby("bio_hash")["provider_id"].transform("count") > 1      #how many bios appear more than once
    q = lambda p: float(words.quantile(p)) if len(words) else None  #pth quartile of word counts (noqa E731)

    #Coverage Summary
    cov = {
        "files": len(files),    #file counts & problems
        "files_with_target_panel": int(ok.sum()),   
        "files_problem": int((~ok).sum()),
        "title_panel_mismatches": int((problems.get("title_matches_panel") == False).sum()),  # noqa: E712
        "duplicate_provider_ids_dropped": n_dupe_ids,
        "providers": len(df),   #provider count
        "with_bio": int(has_bio.sum()),     #bio counts, lengths, copies
        "with_bio_pct": round(100 * has_bio.mean(), 1),
        "bio_words_median": q(0.5), "bio_words_p25": q(0.25), "bio_words_p75": q(0.75),
        "bio_words_min": int(words.min()) if len(words) else None,
        "bio_words_max": int(words.max()) if len(words) else None,
        "bios_that_are_exact_copies": int(copies.sum()),
        "groups": int(df["group_id"].nunique()),
        "largest_group": int(df["group_id"].value_counts().max()),
        "with_other_statements_pct": round(100 * (df["other_statements"].fillna("") != "").mean(), 1),
        "states": df["state"].value_counts().to_dict(),     #state counts, only online percentage, pronouns included percentage
        "online_only_pct": round(100 * df["online_only"].mean(), 1),
        "with_pronouns_pct": round(100 * (df["pronouns"].fillna("") != "").mean(), 1),
        "tag_pct": {c: round(100 * df[c].mean(), 1) for c in ["tag_lgbtq", "tag_trans", "tag_sliding_scale"]},  #checkboxes tagged percentage
    }
    (out / "coverage.json").write_text(json.dumps(cov, indent=2))   #write results to profiles.csv
    print(json.dumps(cov, indent=2))
    print(f"\nWrote {out / 'profiles.csv'} ({len(df)} providers). Problems: {len(problems)} rows in parse_problems.csv")


if __name__ == "__main__":
    main()
