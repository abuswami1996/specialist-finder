"""Deterministic removal of ZocDoc boilerplate from scraped markdown.

ZocDoc profile pages have a consistent structure:
  1. Navigation boilerplate (repeated nav bars, login links) ~70 lines
  2. Provider profile content (the useful part)
  3. Footer boilerplate ("Back to top", directory links, corporate footer)

Within the profile content, there's also noisy appointment calendar data
and repeated UI elements that waste LLM tokens.
"""

import re


_DAY_NAMES = {"Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"}
_MONTH_NAMES = {"Jan", "Feb", "Mar", "Apr", "May", "Jun",
                "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"}


def extract_available_dates(markdown: str, max_dates: int = 3) -> list[str]:
    """Extract the next available appointment dates from a ZocDoc page.

    Parses the appointment calendar grid (repeating Day / Month Day / Count / appts)
    and returns dates that have at least 1 available appointment.
    """
    lines = [line.strip() for line in markdown.split("\n")]
    dates: list[str] = []

    i = 0
    while i < len(lines) - 3 and len(dates) < max_dates:
        day = lines[i]
        if day not in _DAY_NAMES:
            i += 1
            continue
        # Look ahead past blanks for month+day, then count, then "appt(s)"
        rest = [ln for ln in lines[i + 1 : i + 8] if ln]
        if len(rest) < 3:
            i += 1
            continue

        month_day = rest[0]  # e.g. "Apr 23"
        parts = month_day.split()
        if len(parts) != 2 or parts[0] not in _MONTH_NAMES:
            i += 1
            continue

        count_str = rest[1]
        appts_label = rest[2] if len(rest) > 2 else ""

        if appts_label.startswith("appt") and count_str.isdigit() and int(count_str) > 0:
            dates.append(f"{day} {month_day}")

        i += 1

    return dates


def clean_zocdoc_markdown(markdown: str) -> str:
    """Strip boilerplate from a ZocDoc provider profile markdown page.

    Returns the cleaned provider content, or the original markdown
    if the expected structure isn't found.
    """
    content = _extract_profile_section(markdown)
    content = _remove_appointment_calendar(content)
    content = _remove_noise_lines(content)
    content = _collapse_blank_lines(content)
    return content.strip()


def _extract_profile_section(markdown: str) -> str:
    """Extract content between the H1 heading and the footer."""
    lines = markdown.split("\n")

    start_idx = None
    end_idx = len(lines)

    for i, line in enumerate(lines):
        if start_idx is None and line.startswith("# "):
            start_idx = i
        if line.strip() == "Back to top":
            end_idx = i
            break

    if start_idx is None:
        return markdown

    return "\n".join(lines[start_idx:end_idx])


def _remove_appointment_calendar(content: str) -> str:
    """Remove the appointment availability grid.

    Matches blocks from "### Available appointments" through
    "View more availability" (or the next heading/section).
    """
    pattern = r"### Available appointments.*?(?=View more availability|### What patients)"
    content = re.sub(pattern, "", content, flags=re.DOTALL)

    content = re.sub(r"^View more availability\s*$", "", content, flags=re.MULTILINE)
    content = re.sub(r"^View availability\s*$", "", content, flags=re.MULTILINE)

    # Remove the duplicate provider summary card that appears after the calendar
    # Pattern: image link, then "Dr. Name", then "X.XX(N patient ratings)"
    content = re.sub(
        r"!\[.*?\]\(https://d2uur722ua7fvv\.cloudfront\.net/.*?\)\n+"
        r"[A-Za-z\.\s,]+(?:MD|DO|PhD|MPH|NP|PA).*?\n+"
        r"\d+\.\d+\(\d+ patient ratings\)",
        "",
        content,
    )

    return content


_NOISE_PATTERNS = [
    r"^check icon\s*$",
    r".*Base64-Image-Removed.*",
    r"^Loading\.\.\.\s*$",
    r"^New patientExisting patient\s*$",
    r"^In-personVideo visit\s*$",
    r"^insurance shield in network icon\s*$",
    r"^1\. insurance shield in network icon\s*$",
    r"^Most relevantHighest ratedLowest ratedNewestOldest\s*$",
    r"^Most relevant\s*$",
    r"^\w{3}, \w{3} \d+ – \w{3}, \w{3} \d+\s*$",  # "Thu, Apr 23 – Wed, May 6"
    r"^(Mon|Tue|Wed|Thu|Fri|Sat|Sun)\s*$",  # standalone day names
    r"^(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\s+\d+\s*$",  # "Apr 23"
    r"^\d+\s*$",  # standalone numbers (appointment counts)
    r"^appts?\s*$",  # "appts" or "appt"
    r"^No\s*$",  # "No" (no appointments)
    r"^show more\s*$",
    r"^Read more reviews\s*$",
    r"^Read all \d+ patient reviews\s*$",
    r"^Read \d+ reviews\s*$",
    r"^See all\s*$",
    r"^See \d+\+ more popular visit reasons\s*$",
    r"^.*\d+\+\)? more in-network plans.*$",
    r"^More than 1 year ago.*Source: Partner\s*$",
]

_COMPILED_NOISE = [re.compile(p, re.IGNORECASE) for p in _NOISE_PATTERNS]


def _remove_noise_lines(content: str) -> str:
    """Remove individual lines matching known noise patterns."""
    lines = content.split("\n")
    filtered = [line for line in lines if not any(p.match(line.strip()) for p in _COMPILED_NOISE)]
    return "\n".join(filtered)


def _collapse_blank_lines(content: str) -> str:
    """Collapse runs of 3+ blank lines into 2."""
    return re.sub(r"\n{3,}", "\n\n", content)
