"""Pure classification and formatting helpers for the Quest Formatter page.

Keeping this logic free of Streamlit makes it straightforward to test and
lets the page focus on widgets, dialogs and session state.
"""

from __future__ import annotations

import difflib
import hashlib
import html
import re
from dataclasses import dataclass, field
from functools import lru_cache

import pandas as pd

from utils.quest_data import (
    CONDITIONAL_HEADER_RE,
    classify_header,
    normalize_name,
)

# Used by the page to detect a module left behind by a hot reload.
with open(__file__, "rb") as _source_file:
    _SOURCE_HASH = hashlib.sha256(_source_file.read()).hexdigest()


SPEAKER_TYPES = frozenset({"dialogue", "choice_branch"})

PROMPT_GROUPS = (
    (
        "speakers",
        "Speaker Names",
        "Speaker display names. Values from the file's Special Speaker list are "
        "prefilled; adjust them if needed.",
    ),
    (
        "conditions",
        "Conditions & Stage Directions",
        "Conditional branches, notes and stage directions. These still need "
        "to be translated manually.",
    ),
    (
        "optional",
        "Optional Sections",
        "Optional dialogue and optional text section headers. Recurring prefixes "
        "from the file's Field Label list are prefilled.",
    ),
    (
        "locations",
        "Locations",
        "Location headers shown before a scene. Values from the file's Location "
        "list are prefilled; adjust them if needed.",
    ),
    (
        "labels",
        "Field Labels",
        "Labels used for quest descriptions and quest objectives in the output. "
        "Values from the file's Field Label list are prefilled.",
    ),
    (
        "variables",
        "Bracket Content",
        "Placeholder content found in the text, such as {NICKNAME} or gendered "
        "options. {NICKNAME} is prefilled with the localized Traveler name when "
        "available (Japanese uses the `(プレイヤー名)` placeholder), and gendered "
        "options are prefilled using the selected `Gendered content handling` "
        "mode. Leave a field as-is when it does not need a change.",
    ),
)

PROMPT_GROUP_KEYS = tuple(group[0] for group in PROMPT_GROUPS)

CHOICE_PREFIX_RE = re.compile(r"^(?:\d+\.)+\s+")
VARIABLE_RE = re.compile(r"(?:\{[^{}]+\})+")
RUBY_RE = re.compile(r"\s*(\S+)\{RUBY#\[.\](.+?)\}(\S+)\s*")
RUBY_AFTER_WORD_RE = re.compile(r"\s*(\S+)\{RUBY#\[.\](.+?)\}\s*")
RUBY_TAG_RE = re.compile(r"\{RUBY#\[[^\]]\](.+?)\}")
GENDER_PAIR_RE = re.compile(
    r"\{F#([^{}]*)\}\{M#([^{}]*)\}|\{M#([^{}]*)\}\{F#([^{}]*)\}"
)
LONE_FEMALE_RE = re.compile(r"\{F#([^{}]*)\}")
COLOR_TAG_RE = re.compile(
    r"<color=#?([0-9A-Fa-f]{8}|[0-9A-Fa-f]{6})>(.*?)</color>",
    re.IGNORECASE | re.DOTALL,
)
COLOR_SPAN_RE = re.compile(
    r'(<span style="color: [^"]+;">.*?</span>)',
    re.DOTALL,
)
MATERIAL_CONDITION_RE = re.compile(r"^\((Obtain|Submit)\s+(.+)\)$")
QUOTED_NAME_RE = re.compile(r'"([^"]+)"')
TALK_TO_RE = re.compile(
    r"^(Optional Dialogue|Dialogue):\s*Talk to\s+(.+)$",
    re.IGNORECASE,
)

# Languages where the feminine form is built from the masculine stem, so a
# lone ``{F#...}`` suffix can be merged into the preceding word.
GENDER_SUFFIX_LANGUAGES = frozenset({"RU", "FR", "ES"})

# How gendered ``{M#...}{F#...}`` content is written in the output.
GENDER_MODE_MALE_FIRST = "M/F"
GENDER_MODE_FEMALE_FIRST = "F/M"
GENDER_MODE_MALE = "M"
GENDER_MODE_FEMALE = "F"
GENDER_MODE_NONE = "None"

GENDER_MODES = (
    GENDER_MODE_MALE_FIRST,
    GENDER_MODE_FEMALE_FIRST,
    GENDER_MODE_MALE,
    GENDER_MODE_FEMALE,
    GENDER_MODE_NONE,
)

DEFAULT_GENDER_MODE = GENDER_MODE_MALE_FIRST

# Korean quest formatting palette.
KR_BASE_COLOR = "rgba(255, 255, 255, 0.45)"
KR_WHITE = "rgb(255, 255, 255)"
KR_YELLOW = "rgba(255, 214, 128, 1)"

# Indonesian quest formatting palette.
ID_YELLOW = "rgba(255, 214, 128, 1)"
ID_WHITE = "rgb(255, 255, 255)"

# Languages where consecutive lines from the same speaker are merged by default.
COLLAPSE_SPEAKER_LANGUAGES = frozenset({"RU", "JP"})

# Languages where each repeated speaker line gets its own paragraph instead of
# a soft line break. The speaker name is still only shown on the first line.
TALL_REPEATED_LINE_LANGUAGES = frozenset({"RU", "JP"})

# Languages where each quest objective must precede its quest description.
OBJECTIVE_FIRST_LANGUAGES = frozenset({"RU"})

# Languages with a dedicated convention keep it; everything else uses M/F.
GENDER_LANGUAGE_PREFERENCES = {
    "DE": GENDER_MODE_MALE_FIRST,
    "RU": GENDER_MODE_MALE_FIRST,
    "FR": GENDER_MODE_MALE_FIRST,
    "ES": GENDER_MODE_MALE,
    "IT": GENDER_MODE_MALE,
}

# A lone ``{F#...}`` token is treated as a suffix when its content is short.
# Longer content is usually a full replacement word and stays a prompt.
GENDER_SUFFIX_MAX_LENGTH = 4

# Minimum shared prefix length before the masculine/feminine forms are
# shortened to ``base + male suffix / female suffix``.
GENDER_BASE_MIN_LENGTH = 2

# When both forms add a suffix after the shared prefix, the prefix needs to be
# a real stem; otherwise the result reads poorly (``него/ё``).
GENDER_STEM_MIN_LENGTH = 3

# Suffixes that start with these characters split inside the stem
# (``силён/ьна``), so those pairs keep their full forms.
GENDER_BAD_SUFFIX_STARTS = ("ь", "ъ")

# Minimum character similarity before Japanese male/female variants are
# merged with shared text outside the parenthesized differences.
JP_GENDER_MERGE_MIN_SIMILARITY = 0.4


@dataclass
class ClassificationResult:
    df: pd.DataFrame
    prompts: dict[str, dict[str, int]] = field(default_factory=dict)
    auto_localized: dict[str, str] = field(default_factory=dict)
    defaults: dict[str, dict[str, str]] = field(default_factory=dict)
    variable_contexts: dict[str, str] = field(default_factory=dict)
    variable_suffix_contexts: dict[str, str] = field(default_factory=dict)
    has_gendered_content: bool = False
    traveler_name: str = ""

    @property
    def has_prompts(self) -> bool:
        return any(self.prompts.values())


def classify_row(header: str, text: str) -> str:
    """Return the row type for a header/text pair."""

    header = header.strip()
    header_type = classify_header(header)

    if header_type:
        return header_type

    if header and text:
        return "dialogue"

    if header:
        return "sub_mission"

    if text:
        return "action"

    return "blank"


def classify_dialogue(
    dialogue_df: pd.DataFrame,
    speaker_map: dict[str, str] | None = None,
    location_map: dict[str, str] | None = None,
    field_label_map: dict[str, str] | None = None,
    location_keys: set[str] | None = None,
    material_map: dict[str, str] | None = None,
    target_language: str | None = None,
    gender_mode: str | None = None,
    prompt_variables: bool = True,
    prompt_headers: bool = True,
) -> ClassificationResult:
    """Classify dialogue rows and collect the values that need user input.

    ``speaker_map``, ``location_map``, ``field_label_map`` and ``material_map``
    map English keys to localized values (usually taken from the file's
    ``Translation`` section or the shared knowledge base). Matching values are
    prefilled in the prompt groups so the user can still adjust them.
    ``location_keys`` contains every English location key, which lets location
    headers without a comma be recognized even when their target translation is
    missing. Gendered content is prefilled with the value produced by
    ``gender_mode`` (the language's preferred mode by default), so editors can
    still adjust it. Every other header is collected into a prompt group as
    well.
    """

    mode = gender_mode or gender_mode_for(target_language)

    df = _prepare_frame(dialogue_df)
    df["choice_depth"] = 0
    df["condition"] = False
    df["material_condition"] = ""
    df["parenthetical"] = False
    has_gendered_content = any(
        "{M#" in str(value) or "{F#" in str(value)
        for column in ("header", "text")
        for value in df[column]
    )
    normalized_speaker_map = {
        normalize_name(key): str(value).strip()
        for key, value in (speaker_map or {}).items()
        if normalize_name(key) and str(value).strip()
    }
    normalized_location_map = {
        normalize_name(key): str(value).strip()
        for key, value in (location_map or {}).items()
        if normalize_name(key) and str(value).strip()
    }
    normalized_field_label_map = {
        normalize_name(key): str(value).strip()
        for key, value in (field_label_map or {}).items()
        if normalize_name(key) and str(value).strip()
    }
    normalized_material_map = {
        normalize_name(key): str(value).strip()
        for key, value in (material_map or {}).items()
        if normalize_name(key) and str(value).strip()
    }
    normalized_location_keys = {
        normalize_name(key) for key in (location_keys or set()) if normalize_name(key)
    }

    if not normalized_location_keys:
        normalized_location_keys = set(normalized_location_map)

    localized_traveler_name = normalized_speaker_map.get(
        normalize_name("Traveler"),
        "",
    )

    if (
        not localized_traveler_name
        and (target_language or "").strip().upper() == "EN"
    ):
        localized_traveler_name = "Traveler"

    traveler_name = localized_traveler_name

    if target_language == "JP":
        traveler_name = "(プレイヤー名)"

    prompts: dict[str, dict[str, int]] = {key: {} for key in PROMPT_GROUP_KEYS}
    defaults: dict[str, dict[str, str]] = {key: {} for key in PROMPT_GROUP_KEYS}
    auto_localized: dict[str, str] = {}
    variable_contexts: dict[str, str] = {}
    variable_suffix_contexts: dict[str, str] = {}

    def add_prompt(group: str, value: str, default: str | None = None) -> None:
        if value:
            prompts[group][value] = prompts[group].get(value, 0) + 1
            defaults[group].setdefault(value, value if default is None else default)

    def resolve_speaker(row_index: int, speaker: str) -> None:
        df.at[row_index, "header"] = speaker

        localized_name = normalized_speaker_map.get(speaker)

        if localized_name:
            defaults["speakers"][speaker] = localized_name

            if localized_name != speaker:
                auto_localized[speaker] = localized_name

            if prompt_headers:
                add_prompt("speakers", speaker, localized_name)
        elif prompt_headers:
            add_prompt("speakers", speaker, speaker)

    for row_index, row in df.iterrows():
        raw_header = str(row["header"]).strip()
        text = str(row["text"])
        normalized_raw_header = normalize_name(raw_header)
        row_type = classify_row(raw_header, text)

        if (
            row_type == "sub_mission"
            and normalized_raw_header in normalized_location_keys
        ):
            row_type = "location"

        df.at[row_index, "type"] = row_type

        if row_type == "description":
            label = "Quest Description"
            df.at[row_index, "header"] = label
            localized_label = normalized_field_label_map.get(label)

            if localized_label:
                defaults["labels"][label] = localized_label

            if prompt_headers:
                add_prompt("labels", label, localized_label or label)
        elif row_type == "objective":
            label = "Quest Objective"
            df.at[row_index, "header"] = label
            localized_label = normalized_field_label_map.get(label)

            if localized_label:
                defaults["labels"][label] = localized_label

            if prompt_headers:
                add_prompt("labels", label, localized_label or label)
        elif row_type == "addopt":
            normalized_header = normalize_name(raw_header)
            df.at[row_index, "header"] = normalized_header
            lookup_header = _strip_condition_parens(normalized_header)
            localized_optional = _localize_talk_to_header(
                lookup_header,
                normalized_field_label_map,
                normalized_speaker_map,
                target_language,
            )

            if not localized_optional:
                localized_optional = _localize_header_prefix(
                    lookup_header, normalized_field_label_map
                )

            if localized_optional:
                defaults["optional"][normalized_header] = localized_optional

            if prompt_headers:
                add_prompt(
                    "optional",
                    normalized_header,
                    localized_optional or normalized_header,
                )
        elif row_type == "choice_branch":
            prefix_match = CHOICE_PREFIX_RE.match(raw_header)
            depth = (
                prefix_match.group(0).count(".")
                if prefix_match
                else 1
            )
            df.at[row_index, "choice_depth"] = depth
            speaker = normalize_name(CHOICE_PREFIX_RE.sub("", raw_header))
            resolve_speaker(row_index, speaker)
        elif row_type == "location":
            normalized_header = normalize_name(raw_header)
            df.at[row_index, "header"] = normalized_header
            localized_location = normalized_location_map.get(normalized_header)

            if not localized_location:
                localized_location = _localize_compound_location(
                    normalized_header,
                    normalized_location_map,
                    target_language,
                )

            if localized_location:
                defaults["locations"][normalized_header] = localized_location

            if prompt_headers:
                add_prompt(
                    "locations",
                    normalized_header,
                    localized_location or normalized_header,
                )
        elif row_type == "sub_mission":
            normalized_header = _normalize_condition_header(
                normalize_name(raw_header)
            )
            df.at[row_index, "header"] = normalized_header
            material_match = MATERIAL_CONDITION_RE.match(normalized_header)
            df.at[row_index, "material_condition"] = (
                material_match.group(1) if material_match else ""
            )
            df.at[row_index, "parenthetical"] = _is_parenthetical_header(
                normalized_header
            )
            df.at[row_index, "condition"] = bool(
                CONDITIONAL_HEADER_RE.match(
                    _strip_condition_parens(normalized_header)
                )
            )
            localized_condition = _localize_talk_to_header(
                normalized_header,
                normalized_field_label_map,
                normalized_speaker_map,
                target_language,
            )

            if not localized_condition:
                localized_condition = _localize_material_condition(
                    normalized_header,
                    normalized_field_label_map,
                    normalized_material_map,
                )

            if localized_condition:
                defaults["conditions"][normalized_header] = localized_condition

            if prompt_headers:
                add_prompt(
                    "conditions",
                    normalized_header,
                    localized_condition or normalized_header,
                )
        else:
            normalized_header = normalize_name(raw_header)

            if row_type == "dialogue":
                resolve_speaker(row_index, normalized_header)
            else:
                df.at[row_index, "header"] = normalized_header

        if prompt_variables:
            for source in (raw_header, text):
                for match in VARIABLE_RE.finditer(source):
                    token = match.group(0)

                    if "{RUBY#" in token or "{NON_BREAK_SPACE}" in token:
                        continue

                    auto_value = _auto_gender_value(
                        source,
                        match,
                        target_language,
                        mode,
                    )

                    if auto_value is not None:
                        variable_default = auto_value
                    else:
                        variable_default = token

                        if traveler_name:
                            variable_default = token.replace(
                                "{NICKNAME}", traveler_name
                            )

                    add_prompt("variables", token, variable_default)

                    if token not in variable_contexts:
                        context = _variable_context(source, match.start())
                        variable_contexts[token] = context

                        if not context and (
                            "{M#" in token or "{F#" in token
                        ):
                            variable_suffix_contexts[token] = (
                                _variable_suffix_context(source, match.end())
                            )

    return ClassificationResult(
        df=df,
        prompts=prompts,
        auto_localized=auto_localized,
        defaults=defaults,
        variable_contexts=variable_contexts,
        variable_suffix_contexts=variable_suffix_contexts,
        has_gendered_content=has_gendered_content,
        traveler_name=localized_traveler_name,
    )


def apply_translations(
    classified_df: pd.DataFrame,
    translations: dict[str, dict[str, str]],
    defaults: dict[str, dict[str, str]] | None = None,
) -> None:
    """Apply grouped prompt values to headers and text.

    Values provided in ``defaults`` (for example the auto-localized Special
    Speaker names) are used when a group is not present in ``translations``.
    Replacements are intentionally scoped: speaker names only touch the
    speaker cell, so translating ``Jeht`` cannot accidentally rewrite prose.
    """

    defaults = defaults or {}

    groups = {}

    for key in PROMPT_GROUP_KEYS:
        group_values = {
            original: translated.strip() or original
            for original, translated in defaults.get(key, {}).items()
        }
        group_values.update(
            {
                original: translated.strip() or original
                for original, translated in translations.get(key, {}).items()
            }
        )
        groups[key] = group_values

    variables = sorted(groups["variables"].items(), key=lambda item: len(item[0]), reverse=True)

    for row_index, row in classified_df.iterrows():
        row_type = row["type"]
        header = str(row["header"])
        text = str(row["text"])

        if row_type in SPEAKER_TYPES:
            header = groups["speakers"].get(header, header)
        elif row_type == "addopt":
            header = groups["optional"].get(header, header)
        elif row_type == "sub_mission":
            header = groups["conditions"].get(header, header)
        elif row_type == "location":
            header = groups["locations"].get(header, header)
        elif row_type in {"description", "objective"}:
            header = groups["labels"].get(header, header)

        for original, translated in variables:
            if translated != original:
                header = header.replace(original, translated)
                text = text.replace(original, translated)

        classified_df.at[row_index, "header"] = header
        classified_df.at[row_index, "text"] = text


def _description_table(
    header: str,
    text: str,
    language_preset: str,
) -> str:
    """Render a quest description box for the given language preset."""

    match language_preset:
        case "EN":
            content = _wrap_with_base_color(
                "<strong>%s: </strong> %s" % (header, text),
                "rgb(255, 255, 255)",
            )
        case "RU":
            content = (
                _wrap_with_base_color(
                    "<strong>%s: </strong>" % header,
                    "rgb(255, 255, 255)",
                )
                + text
            )
        case "CHS":
            content = (
                _wrap_with_base_color(
                    "<strong>%s：</strong>" % header,
                    "rgb(255, 255, 255)",
                )
                + text
            )
        case "KR":
            content = _wrap_with_base_color(
                "<strong>%s: </strong>%s" % (header, text),
                "rgb(255, 255, 255)",
            )
        case "ID":
            content = (
                _wrap_with_base_color(
                    "<strong>%s: </strong>" % header,
                    ID_YELLOW,
                )
                + _wrap_with_base_color(text, ID_WHITE)
            )
        case _:
            content = "<strong>%s: </strong>%s" % (header, text)

    return """
                        <table>
                            <tbody>
                                <tr>
                                    <td colspan="1" rowspan="1">
                                        <p>%s</p>
                                    </td>
                                </tr>
                            </tbody>
                        </table>
                        """ % content


def _objective_key_parts(header: str) -> tuple[int, ...] | None:
    """Return the numeric parts of an objective key, if it has any."""

    key = header.strip()

    if not key:
        return None

    parts = key.split(".")

    if not all(part.isdigit() for part in parts):
        return None

    if len(parts) > 1 and all(part == "0" for part in parts[1:]):
        parts = parts[:1]

    return tuple(int(part) for part in parts)


def _render_objective_nodes(
    nodes: list[dict[str, object]],
    ordered: bool,
) -> str:
    tag = "ol" if ordered else "ul"
    html_data = ["<%s>" % tag]

    for node in nodes:
        html_data.append("<li><p>%s</p>" % node["text"])

        if node["children"]:
            html_data.append(
                _render_objective_nodes(node["children"], False)
            )

        html_data.append("</li>")

    html_data.append("</%s>" % tag)
    return "".join(html_data)


def format_objective(
    objective_df: pd.DataFrame,
    target_language: str | None = None,
    gender_mode: str | None = None,
    field_label_map: dict[str, str] | None = None,
) -> str:
    preset = markup_preset_for(target_language)
    normalized_label_map = {
        normalize_name(key): value
        for key, value in (field_label_map or {}).items()
    }
    description_html = ""
    objective_entries: list[tuple[tuple[int, ...] | None, str]] = []

    for _, row in objective_df.iterrows():
        header = "" if row.get("header") is None else str(row["header"]).strip()

        if not header:
            continue

        text = "" if row.get("text") is None else str(row["text"])
        text = _literal_newlines_to_breaks(text)
        text = _replace_color_tags(text)

        if target_language:
            text = _replace_gender_pairs(
                text,
                target_language,
                gender_mode or gender_mode_for(target_language),
            )

        if classify_row(header, text) == "description":
            label = normalized_label_map.get(normalize_name(header), header)

            if target_language:
                label = _replace_gender_pairs(
                    label,
                    target_language,
                    gender_mode or gender_mode_for(target_language),
                )

            description_html += _description_table(label, text, preset)
        else:
            if preset == "ID":
                text = _wrap_with_base_color(text, ID_WHITE)

            objective_entries.append((_objective_key_parts(header), text))

    nodes: list[dict[str, object]] = []
    nodes_by_key: dict[tuple[int, ...], dict[str, object]] = {}

    for parts, text in objective_entries:
        node: dict[str, object] = {
            "parts": parts,
            "text": text,
            "children": [],
        }
        nodes.append(node)

        if parts is not None:
            nodes_by_key[parts] = node

    roots: list[dict[str, object]] = []

    for node in nodes:
        parts = node["parts"]
        parent_parts = (
            parts[:-1]
            if isinstance(parts, tuple) and len(parts) > 1
            else ()
        )
        parent = nodes_by_key.get(parent_parts) if parent_parts else None

        if parent is not None:
            parent["children"].append(node)
        else:
            roots.append(node)

    return description_html + _render_objective_nodes(roots, True)


def markup_preset_for(language: str | None) -> str:
    """Return the dialogue markup preset used for a target language."""

    if language == "CHS":
        return "CHS"

    if language == "KR":
        return "KR"

    if language == "ID":
        return "ID"

    return "RU" if language in {"RU", "JP"} else "EN"


def _order_objective_before_description(
    classified_dialogue_df: pd.DataFrame,
) -> pd.DataFrame:
    """Swap a description with the objective that follows it, pair by pair."""

    if classified_dialogue_df.empty:
        return classified_dialogue_df

    rows = list(classified_dialogue_df.iterrows())
    changed = True

    while changed:
        changed = False

        for position, (_, row) in enumerate(rows):
            if row["type"] != "description":
                continue

            previous = position - 1

            while previous >= 0 and rows[previous][1]["type"] == "blank":
                previous -= 1

            if previous >= 0 and rows[previous][1]["type"] == "objective":
                continue

            next_position = position + 1

            while (
                next_position < len(rows)
                and rows[next_position][1]["type"] == "blank"
            ):
                next_position += 1

            if (
                next_position >= len(rows)
                or rows[next_position][1]["type"] != "objective"
            ):
                continue

            rows[position], rows[next_position] = (
                rows[next_position],
                rows[position],
            )
            changed = True
            break

    return pd.DataFrame([row for _, row in rows]).reset_index(drop = True)


def _order_leading_location_first(
    classified_dialogue_df: pd.DataFrame,
) -> pd.DataFrame:
    """Move the opening location above any quest summary rows."""

    if classified_dialogue_df.empty:
        return classified_dialogue_df

    rows = list(classified_dialogue_df.iterrows())
    location_position = next(
        (
            position
            for position, (_, row) in enumerate(rows)
            if row["type"] == "location"
        ),
        None,
    )

    if location_position is None:
        return classified_dialogue_df

    summary_types = {"description", "objective", "sub_mission", "blank"}

    if any(
        rows[position][1]["type"] not in summary_types
        for position in range(location_position)
    ):
        return classified_dialogue_df

    first_content = next(
        (
            position
            for position, (_, row) in enumerate(rows)
            if row["type"] != "blank"
        ),
        0,
    )

    if location_position == first_content:
        return classified_dialogue_df

    location_row = rows.pop(location_position)
    rows.insert(first_content, location_row)

    return pd.DataFrame([row for _, row in rows]).reset_index(drop = True)


def _append_blank_paragraph(html_data: str) -> str:
    """Append an empty paragraph unless one is already at the end."""

    if html_data.rstrip().endswith("<p></p>"):
        return html_data

    return html_data + "<p></p>"


def _material_condition_kind(row: pd.Series) -> str:
    """Return ``Obtain``/``Submit`` for material conditions, if any."""

    kind = str(row.get("material_condition") or "")

    if kind:
        return kind

    match = MATERIAL_CONDITION_RE.match(str(row.get("header", "")).strip())
    return match.group(1) if match else ""


def _is_parenthetical_header(header: str) -> bool:
    text = str(header).strip()
    return text.startswith(("(", "（")) and text.endswith((")", "）"))


def _is_parenthetical_row(row: pd.Series) -> bool:
    value = row.get("parenthetical")

    if value is not None and not pd.isna(value):
        return bool(value)

    return _is_parenthetical_header(str(row.get("header", "")))


def _is_condition_row(row: pd.Series, has_condition_column: bool) -> bool:
    if has_condition_column:
        return bool(row.get("condition", False))

    return bool(
        CONDITIONAL_HEADER_RE.match(
            _strip_condition_parens(str(row.get("header", "")))
        )
    )


def _indonesian_dialogue_content(
    header: str,
    text: str,
    traveler_name: str | None = None,
) -> str:
    """Render an Indonesian speaker line with a bold white speaker name."""

    dialogue_header = _wrap_with_base_color(
        "<strong>%s: </strong>" % header,
        ID_WHITE,
    )
    normalized_header = normalize_name(header).casefold()
    is_traveler = normalized_header == "traveler" or bool(
        traveler_name
        and normalized_header == normalize_name(traveler_name).casefold()
    )

    if is_traveler:
        text = _wrap_with_base_color(text, ID_WHITE)

    return dialogue_header + text


def _ensure_nested_table_gap(
    html_data: str,
    opened_tags: list[str],
) -> str:
    """Keep consecutive nested tables from touching inside an outer table."""

    if not opened_tags:
        return html_data

    stripped = html_data.rstrip()

    if stripped.endswith("<p></p>") or stripped.endswith("<br>"):
        return html_data

    if stripped.endswith("</table>"):
        return html_data + "<p></p>"

    return html_data


def format_dialogue(
    classified_dialogue_df: pd.DataFrame,
    preset: str = "EN",
    target_language: str | None = None,
    gender_mode: str | None = None,
    collapse_speakers: bool = False,
    show_gendered_note: bool = False,
    traveler_name: str | None = None,
) -> str:
    if preset == "CHS":
        language_preset = "CHS"
    elif preset == "KR":
        language_preset = "KR"
    elif preset == "ID":
        language_preset = "ID"
    elif preset in {"RU", "JP"}:
        language_preset = "RU"
    else:
        language_preset = "EN"

    output_language = target_language or preset

    if output_language in OBJECTIVE_FIRST_LANGUAGES:
        classified_dialogue_df = _order_objective_before_description(
            classified_dialogue_df
        )

    classified_dialogue_df = _order_leading_location_first(
        classified_dialogue_df
    )

    is_japanese = target_language == "JP"
    is_korean = target_language == "KR"
    is_indonesian = output_language == "ID"
    has_condition_column = "condition" in classified_dialogue_df.columns

    # RU always uses depth-aware choice nesting. Other languages keep their
    # existing choice layout unless the file actually contains nested choices,
    # so non-nested output stays unchanged.
    has_nested_choices = False

    if (
        "choice_depth" in classified_dialogue_df.columns
        and not classified_dialogue_df.empty
    ):
        has_nested_choices = bool(
            (
                pd.to_numeric(
                    classified_dialogue_df["choice_depth"],
                    errors = "coerce",
                )
                > 1
            ).any()
        )

    uses_depth_choices = (
        output_language == "RU"
        or is_indonesian
        or (
            output_language != "JP"
            and not is_japanese
            and has_nested_choices
        )
    )

    kr_meta_table_open = False
    jp_choice_open = False
    jp_choice_closed = False

    html_data = ""
    opened_tags: list[str] = []
    seen_dialogue_content = False
    seen_location = False
    pending_choice_speaker: str | None = None
    optional_last_speaker: str | None = None
    pending_optional_header: str | None = None
    current_conditional = ""
    conditional_table_open = False
    conditional_last_speaker: str | None = None
    current_optional_block = ""
    optional_block_open = False
    choice_depth_stack: list[int] = []
    choice_group_stack: list[bool] = []

    def _pop_opened_tag() -> str:
        """Pop an open table tag and keep the choice-depth stack in sync."""

        tag = opened_tags.pop()

        if tag == "choice_branch" and choice_depth_stack:
            choice_depth_stack.pop()

            if choice_group_stack:
                choice_group_stack.pop()

        return tag

    def _remove_choice_tag() -> None:
        """Remove an open choice tag and keep the depth stack in sync."""

        if "choice_branch" not in opened_tags:
            return

        opened_tags.remove("choice_branch")

        if choice_depth_stack:
            choice_depth_stack.pop()

        if choice_group_stack:
            choice_group_stack.pop()

    def _close_choice_table() -> bool:
        """Close the innermost choice table, if it is still the open table."""

        nonlocal html_data

        if not opened_tags or opened_tags[-1] != "choice_branch":
            return False

        html_data += """
                                    </td>
                                </tr>
                            </tbody>
                        </table>
                    """
        _pop_opened_tag()

        return True

    if is_japanese and show_gendered_note:
        html_data += (
            "<p>※主人公に空、蛍どちらを選んだかによって会話に差異が生じる。"
            "空を選んだ場合は♂、蛍を選んだ場合は♀として、以下のように記載。<br>"
            "例: (♂俺 ♀私)には見えて、ティレルには見えない魔物もいる"
            "(♂みたいだ ♀みたい)…</p>"
            "<p></p><hr><p></p>"
        )

    for row_index, row in classified_dialogue_df.iterrows():
        last_row_type = (
            classified_dialogue_df.at[row_index - 1, "type"] if row_index > 0 else None
        )
        previous_header = (
            str(classified_dialogue_df.at[row_index - 1, "header"])
            if row_index > 0
            else ""
        )
        next_row_type = (
            classified_dialogue_df.at[row_index + 1, "type"]
            if row_index < (len(classified_dialogue_df) - 1)
            else None
        )
        next_content_type = next_row_type
        lookahead_index = row_index + 1

        while (
            lookahead_index < len(classified_dialogue_df)
            and classified_dialogue_df.at[lookahead_index, "type"] == "blank"
        ):
            lookahead_index += 1

        if lookahead_index < len(classified_dialogue_df):
            next_content_type = classified_dialogue_df.at[lookahead_index, "type"]

        previous_content_type = last_row_type
        lookbehind_index = row_index - 1

        while (
            lookbehind_index >= 0
            and classified_dialogue_df.at[lookbehind_index, "type"] == "blank"
        ):
            lookbehind_index -= 1

        if lookbehind_index >= 0:
            previous_content_type = classified_dialogue_df.at[
                lookbehind_index,
                "type",
            ]

        next_note_target_type = next_content_type
        note_lookahead_index = row_index + 1

        while (
            note_lookahead_index < len(classified_dialogue_df)
            and classified_dialogue_df.at[note_lookahead_index, "type"]
            in {"blank", "sub_mission"}
        ):
            note_lookahead_index += 1

        if note_lookahead_index < len(classified_dialogue_df):
            next_note_target_type = classified_dialogue_df.at[note_lookahead_index, "type"]

        if (
            uses_depth_choices
            and len(choice_depth_stack) > 1
            and choice_group_stack
            and choice_group_stack[-1]
            and row["type"]
            not in {"choice_branch", "choice_flag", "blank", "missing"}
            and _close_choice_table()
        ):
            while (
                len(choice_depth_stack) > 1
                and choice_group_stack
                and choice_group_stack[-1]
            ):
                if not _close_choice_table():
                    break

        jp_choice_closed = False

        if (
            is_korean
            and kr_meta_table_open
            and (
                row["type"] not in {"description", "objective", "blank"}
                or (
                    row["type"] == "blank"
                    and next_content_type not in {"description", "objective"}
                )
            )
        ):
            html_data += """
                                        </td>
                                    </tr>
                                </tbody>
                            </table>
                            """
            kr_meta_table_open = False

        if (
            is_japanese
            and jp_choice_open
            and (
                row["type"]
                in {
                    "choice_flag",
                    "location",
                    "objective",
                    "description",
                    "addopt",
                    "sub_mission",
                }
                or (
                    row["type"] == "blank"
                    and next_content_type != "choice_branch"
                )
            )
        ):
            html_data += """
                                        </td>
                                    </tr>
                                </tbody>
                            </table>
                            """

            if "choice_branch" in opened_tags:
                opened_tags.remove("choice_branch")

            jp_choice_open = False
            jp_choice_closed = True

        text = prepare_text(str(row["text"]), target_language, gender_mode)
        header = _replace_color_tags(str(row["header"]))

        if target_language:
            header = _replace_gender_pairs(
                header,
                target_language,
                gender_mode or gender_mode_for(target_language),
            )

        if target_language == "JP":
            header = _replace_japanese_ruby(header)

        row_optional = (
            str(row.get("optional", "") or "")
            if output_language == "RU"
            else ""
        )
        new_optional = row_optional != current_optional_block

        if new_optional:
            if current_optional_block and optional_block_open:
                if kr_meta_table_open:
                    html_data += """
                                        </td>
                                    </tr>
                                </tbody>
                            </table>
                            """
                    kr_meta_table_open = False

                if "addopt" in opened_tags:
                    while opened_tags:
                        tag = opened_tags[-1]
                        html_data += """
                                        </td>
                                    </tr>
                                </tbody>
                            </table>
                            """
                        _pop_opened_tag()

                        if tag == "choice_branch":
                            jp_choice_open = False

                        if tag == "addopt":
                            break

                jp_choice_open = False
                optional_block_open = False
                optional_last_speaker = None

            current_optional_block = row_optional

        if row_optional and not optional_block_open:
            html_data += """
                    <table>
                        <tbody>
                            <tr>
                                <td colspan="1" rowspan="1">
                    """
            opened_tags.append("addopt")
            optional_block_open = True
            optional_last_speaker = None
            pending_optional_header = None

        row_conditional = str(row.get("conditional", "") or "")
        new_conditional = row_conditional != current_conditional

        if new_conditional:
            if current_conditional and conditional_table_open:
                if kr_meta_table_open:
                    html_data += """
                                        </td>
                                    </tr>
                                </tbody>
                            </table>
                            """
                    kr_meta_table_open = False

                if "conditional" in opened_tags:
                    while opened_tags:
                        tag = opened_tags[-1]
                        html_data += """
                                </td>
                            </tr>
                        </tbody>
                    </table>
                    """
                        _pop_opened_tag()

                        if tag == "choice_branch":
                            jp_choice_open = False

                        if tag == "conditional":
                            break

                jp_choice_open = False
                conditional_table_open = False
                conditional_last_speaker = None

            current_conditional = row_conditional

        if (
            row_conditional
            and not conditional_table_open
            and not new_conditional
            and row["type"] != "blank"
        ):
            if uses_depth_choices:
                html_data = _ensure_nested_table_gap(
                    html_data, opened_tags
                )

            html_data += """
                    <table>
                        <tbody>
                            <tr>
                                <td colspan="1" rowspan="1">
                    """
            opened_tags.append("conditional")
            conditional_table_open = True
            conditional_last_speaker = None

        if pending_optional_header is not None and row["type"] in {
            "description",
            "objective",
            "location",
            "sub_mission",
            "missing",
        }:
            pending_optional_header = None

        match row["type"]:
            case "description":
                if language_preset == "KR":
                    if not kr_meta_table_open:
                        html_data += """
                            <table>
                                <tbody>
                                    <tr>
                                        <td colspan="1" rowspan="1">
                            """
                        kr_meta_table_open = True

                    description_content = _wrap_with_base_color(
                        "<strong>%s: </strong>%s" % (header, text),
                        "rgb(255, 255, 255)",
                    )
                    html_data += "<p>%s</p>" % description_content
                else:
                    html_data += _description_table(header, text, language_preset)
            case "objective":
                if output_language == "RU" and html_data.strip():
                    html_data = _append_blank_paragraph(html_data)

                match language_preset:
                    case "EN":
                        html_data += """
                        <table>
                            <tbody>
                                <tr>
                                    <td colspan="1" rowspan="1">
                                        <p><strong>%s: </strong>%s</p>
                                    </td>
                                </tr>
                            </tbody>
                        </table>
                        """ % (header, text)
                    case "RU":
                        objective_content = _wrap_with_base_color(
                            "<strong>%s: </strong>%s" % (header, text),
                            "rgb(255, 255, 255)",
                        )
                        html_data += """
                        <table>
                            <tbody>
                                <tr>
                                    <td colspan="1" rowspan="1">
                                        <p>%s</p>
                                    </td>
                                </tr>
                            </tbody>
                        </table>
                        """ % objective_content
                    case "CHS":
                        objective_content = _wrap_with_base_color(
                            "<strong>%s：</strong>%s" % (header, text),
                            "rgb(255, 255, 255)",
                        )
                        html_data += """
                        <table>
                            <tbody>
                                <tr>
                                    <td colspan="1" rowspan="1">
                                        <p>%s</p>
                                    </td>
                                </tr>
                            </tbody>
                        </table>
                        """ % objective_content
                    case "ID":
                        objective_content = (
                            _wrap_with_base_color(
                                "<strong>%s: </strong>" % header,
                                ID_YELLOW,
                            )
                            + _wrap_with_base_color(text, ID_WHITE)
                        )
                        html_data += """
                        <table>
                            <tbody>
                                <tr>
                                    <td colspan="1" rowspan="1">
                                        <p>%s</p>
                                    </td>
                                </tr>
                            </tbody>
                        </table>
                        """ % objective_content
                    case "KR":
                        if not kr_meta_table_open:
                            html_data += """
                            <table>
                                <tbody>
                                    <tr>
                                        <td colspan="1" rowspan="1">
                            """
                            kr_meta_table_open = True

                        html_data += "<p><strong>%s: </strong>%s</p>" % (
                            header,
                            text,
                        )

                if (
                    output_language == "RU"
                    and next_content_type
                    not in {None, "blank", "missing", "description"}
                ):
                    html_data += "<p></p>"
            case "missing":
                continue
            case "addopt":
                optional_last_speaker = None
                optional_header = header

                if output_language == "RU":
                    if "addopt" in opened_tags:
                        while opened_tags:
                            tag = opened_tags[-1]
                            html_data += """
                                        </td>
                                    </tr>
                                </tbody>
                            </table>
                            """
                            _pop_opened_tag()

                            if tag == "addopt":
                                break

                    html_data += "<p>%s</p>" % optional_header
                    pending_optional_header = optional_header
                    continue

                if language_preset == "CHS":
                    optional_header = _use_fullwidth_colon(optional_header)

                if language_preset == "KR":
                    html_data += """
                    <table>
                        <tbody>
                            <tr>
                                <td colspan="1" rowspan="1">
                                    <p><span style="color: %s;"><strong>%s</strong></span></p>
                    """ % (KR_YELLOW, optional_header)
                elif language_preset == "ID":
                    html_data += """
                    <table>
                        <tbody>
                            <tr>
                                <td colspan="1" rowspan="1">
                                    <p><span style="color: %s;"><strong><em>%s</em></strong></span></p>
                    """ % (ID_WHITE, optional_header)
                else:
                    html_data += """
                    <p>%s</p>
                    <table>
                        <tbody>
                            <tr>
                                <td colspan="1" rowspan="1">
                    """ % optional_header

                opened_tags.append("addopt")
            case "choice_flag":
                if uses_depth_choices and choice_depth_stack:
                    next_depth = 1

                    for lookahead_index in range(
                        row_index + 1, len(classified_dialogue_df)
                    ):
                        lookahead_type = classified_dialogue_df.at[
                            lookahead_index, "type"
                        ]

                        if lookahead_type == "blank":
                            continue

                        if lookahead_type == "choice_branch":
                            next_depth = int(
                                classified_dialogue_df.iloc[
                                    lookahead_index
                                ].get("choice_depth", 1)
                                or 1
                            )

                        break

                    while (
                        choice_depth_stack
                        and choice_depth_stack[-1] >= next_depth
                        and _close_choice_table()
                    ):
                        pass
                elif "choice_branch" in opened_tags:
                    opened_tags.reverse()

                    html_data += """
                                </td>
                            </tr>
                        </tbody>
                    </table>
                    """

                    opened_tags.remove("choice_branch")
                    opened_tags.reverse()

                continue
            case "choice_branch":
                if pending_optional_header is not None:
                    if output_language == "RU":
                        html_data += """
                    <table>
                        <tbody>
                            <tr>
                                <td colspan="1" rowspan="1">
                    """
                        opened_tags.append("addopt")

                    pending_optional_header = None

                seen_dialogue_content = True

                match language_preset:
                    case "CHS":
                        choice_content = _wrap_with_base_color(
                            "<strong>%s：</strong>%s" % (header, text),
                            "rgb(255, 255, 255)",
                        )
                    case "KR":
                        choice_content = (
                            '<span style="color: %s;">%s</span>'
                            '<span style="color: %s;">:</span> '
                            '<span style="color: %s;">%s</span>'
                            % (
                                KR_YELLOW,
                                header,
                                KR_BASE_COLOR,
                                KR_BASE_COLOR,
                                text,
                            )
                        )
                    case "EN":
                        choice_content = _wrap_with_base_color(
                            "%s: %s" % (header, text),
                            "rgb(255, 255, 255)",
                        )
                    case "ID":
                        choice_content = _indonesian_dialogue_content(
                            header,
                            text,
                            traveler_name,
                        )
                    case _:
                        choice_content = _wrap_with_base_color(
                            "<strong>%s: </strong>%s" % (header, text),
                            "rgb(255, 255, 255)",
                        )

                if uses_depth_choices:
                    depth = int(row.get("choice_depth", 1) or 1)

                    if is_indonesian:
                        while (
                            choice_depth_stack
                            and choice_depth_stack[-1] > depth
                            and _close_choice_table()
                        ):
                            pass
                    else:
                        while (
                            choice_depth_stack
                            and choice_depth_stack[-1] >= depth
                            and _close_choice_table()
                        ):
                            pass

                    previous_depth = 0

                    if row_index > 0:
                        try:
                            previous_depth = int(
                                classified_dialogue_df.at[
                                    row_index - 1, "choice_depth"
                                ]
                                or 0
                            )
                        except (TypeError, ValueError):
                            previous_depth = 0

                    is_sibling_group = (
                        last_row_type == "choice_branch"
                        and previous_depth == depth
                    )

                    if (
                        is_indonesian
                        and choice_depth_stack
                        and choice_depth_stack[-1] == depth
                    ):
                        # Indonesian choices at the same depth share one
                        # table; each option is another row in that table.
                        html_data += """
                                    </td>
                                </tr>
                                <tr>
                                    <td colspan="1" rowspan="1">
                                        <p>%s</p>
                        """ % choice_content

                        if choice_group_stack:
                            choice_group_stack[-1] = is_sibling_group

                        pending_choice_speaker = header
                        continue

                    html_data = _ensure_nested_table_gap(
                        html_data, opened_tags
                    )
                    html_data += """
                        <table>
                            <tbody>
                                <tr>
                                    <td colspan="1" rowspan="1">
                                        <p>%s</p>
                        """ % choice_content

                    opened_tags.append("choice_branch")
                    choice_depth_stack.append(depth)
                    choice_group_stack.append(is_sibling_group)
                    pending_choice_speaker = header
                    continue

                if is_japanese and jp_choice_open:
                    # Add another option row to the open choice group.
                    html_data += """
                                    </td>
                                </tr>
                                <tr>
                                    <td colspan="1" rowspan="1">
                                        <p>%s</p>
                    """ % choice_content
                else:
                    if (
                        last_row_type != "choice_flag"
                        and "choice_branch" in opened_tags
                    ):
                        opened_tags.reverse()

                        html_data += """
                                    </td>
                                </tr>
                            </tbody>
                        </table>
                        """

                        opened_tags.remove("choice_branch")
                        opened_tags.reverse()

                    if output_language == "RU":
                        html_data = _ensure_nested_table_gap(
                            html_data, opened_tags
                        )

                    html_data += """
                        <table>
                            <tbody>
                                <tr>
                                    <td colspan="1" rowspan="1">
                                        <p>%s</p>
                        """ % choice_content

                    opened_tags.append("choice_branch")

                    if is_japanese:
                        jp_choice_open = True

                if output_language == "RU":
                    pending_choice_speaker = header
            case "location":
                if (seen_dialogue_content or seen_location) and not (
                    row_optional and new_optional
                ):
                    html_data += "<hr><p></p>"

                seen_location = True

                match language_preset:
                    case "EN":
                        location_content = _wrap_with_base_color(
                            "<strong>%s</strong>" % header,
                            "rgb(236, 229, 216)",
                        )
                        html_data += """
                        <p>%s</p>
                        """ % location_content
                    case "RU":
                        location_color = (
                            "rgba(235, 228, 216, 1)"
                            if is_japanese
                            else "rgb(255, 255, 255)"
                        )
                        location_content = _wrap_with_base_color(
                            header
                            if is_japanese
                            else "<strong>%s</strong>" % header,
                            location_color,
                        )
                        html_data += """
                        <p>%s</p>
                        """ % location_content
                    case "CHS":
                        location_content = _wrap_with_base_color(
                            "<strong>%s</strong>" % header,
                            "rgb(255, 255, 255)",
                        )
                        html_data += """
                        <p>%s</p>
                        """ % location_content
                    case "KR":
                        html_data += """
                        <p><span style="color: rgb(236, 229, 216);">%s</span></p>
                        """ % header
                    case "ID":
                        location_content = _wrap_with_base_color(
                            "<strong>%s</strong>" % header,
                            ID_YELLOW,
                        )
                        html_data += """
                        <p>%s</p>
                        """ % location_content
            case "dialogue":
                if pending_optional_header is not None:
                    if output_language == "RU":
                        html_data += """
                    <table>
                        <tbody>
                            <tr>
                                <td colspan="1" rowspan="1">
                    """
                        opened_tags.append("addopt")

                    pending_optional_header = None

                seen_dialogue_content = True

                if (
                    last_row_type == "objective"
                    and not is_korean
                    and not is_japanese
                    and output_language != "RU"
                ):
                    html_data += "<p></p>"

                if pending_choice_speaker is not None:
                    if (
                        output_language == "RU"
                        and "choice_branch" in opened_tags
                        and header != pending_choice_speaker
                    ):
                        html_data = _append_blank_paragraph(html_data)

                    pending_choice_speaker = None

                if "addopt" in opened_tags:
                    if (
                        output_language == "RU"
                        and "choice_branch" not in opened_tags
                        and optional_last_speaker is not None
                        and header != optional_last_speaker
                    ):
                        html_data = _append_blank_paragraph(html_data)

                    optional_last_speaker = header
                else:
                    optional_last_speaker = None

                if "conditional" in opened_tags:
                    if (
                        output_language == "RU"
                        and "choice_branch" not in opened_tags
                        and "addopt" not in opened_tags
                        and conditional_last_speaker is not None
                        and header != conditional_last_speaker
                    ):
                        html_data = _append_blank_paragraph(html_data)

                    conditional_last_speaker = header
                else:
                    conditional_last_speaker = None

                is_traveler_speaker = False

                if is_japanese:
                    normalized_header = normalize_name(header).casefold()
                    is_traveler_speaker = normalized_header == "traveler" or bool(
                        traveler_name
                        and normalized_header
                        == normalize_name(traveler_name).casefold()
                    )

                if is_traveler_speaker and not opened_tags:
                    html_data += """
                    <table>
                        <tbody>
                            <tr>
                                <td colspan="1" rowspan="1">
                                    <p><span style="color: rgb(255, 255, 255);"><strong>%s: </strong>%s</span></p>
                                </td>
                            </tr>
                        </tbody>
                    </table>
                    """ % (header, text)
                    continue

                if (
                    is_japanese
                    and opened_tags
                    and opened_tags[-1] in {"choice_branch", "addopt", "action"}
                    and last_row_type in {"dialogue", "choice_branch", "action"}
                    and previous_header != header
                ):
                    html_data += "<p></p>"

                if (
                    collapse_speakers
                    and last_row_type == "dialogue"
                    and previous_header == header
                    and html_data.endswith("</p>")
                    and text.strip()
                ):
                    if output_language in TALL_REPEATED_LINE_LANGUAGES:
                        html_data += "<p>%s</p>" % text
                    else:
                        html_data = html_data[:-4] + "<br>%s</p>" % text
                else:
                    match language_preset:
                        case "EN":
                            dialogue_header = _wrap_with_base_color(
                                "%s: " % header,
                                "rgb(255, 255, 255)",
                            )
                            html_data += """<p>%s%s</p>""" % (
                                dialogue_header,
                                text,
                            )
                        case "RU":
                            dialogue_header = _wrap_with_base_color(
                                "<strong>%s: </strong>" % header,
                                "rgb(255, 255, 255)",
                            )

                            if is_japanese:
                                html_data += """<p>%s</p><p>%s</p>""" % (
                                    dialogue_header,
                                    text,
                                )
                            else:
                                html_data += """<p>%s<br>%s</p>""" % (
                                    dialogue_header,
                                    text,
                                )
                        case "CHS":
                            dialogue_header = _wrap_with_base_color(
                                "<strong>%s：</strong>" % header,
                                "rgb(255, 255, 255)",
                            )
                            html_data += """<p>%s<br>%s</p>""" % (
                                dialogue_header,
                                text,
                            )
                        case "KR":
                            inside_box = bool(
                                opened_tags
                                and opened_tags[-1] in {"addopt", "choice_branch"}
                            )

                            if inside_box:
                                speaker_color = KR_YELLOW
                            else:
                                speaker_color = KR_WHITE

                            text_color = KR_BASE_COLOR

                            dialogue_header = (
                                '<span style="color: %s;">%s</span>'
                                '<span style="color: %s;">:</span>'
                                % (speaker_color, header, KR_BASE_COLOR)
                            )
                            html_data += (
                                '<p>%s <span style="color: %s;">%s</span></p>'
                                % (dialogue_header, text_color, text)
                            )
                        case "ID":
                            html_data += "<p>%s</p>" % _indonesian_dialogue_content(
                                header,
                                text,
                                traveler_name,
                            )
            case "sub_mission":
                is_condition_note = bool(row.get("condition", False))

                if "condition" not in classified_dialogue_df.columns:
                    is_condition_note = bool(
                        CONDITIONAL_HEADER_RE.match(
                            _strip_condition_parens(str(row["header"]))
                        )
                    )

                if (
                    is_condition_note
                    and "choice_branch" in opened_tags
                    and next_note_target_type in {"choice_branch", "choice_flag"}
                ):
                    opened_tags.reverse()

                    html_data += """
                                </td>
                            </tr>
                        </tbody>
                    </table>
                    """

                    _remove_choice_tag()
                    opened_tags.reverse()

                if (
                    last_row_type == "objective"
                    and not is_japanese
                    and output_language != "RU"
                ):
                    html_data += "<p></p>"

                material_kind = _material_condition_kind(row)

                if language_preset == "ID":
                    annotation_color = (
                        ID_YELLOW if material_kind == "Obtain" else ID_WHITE
                    )
                    html_data += (
                        '<p><em><span style="color: %s;">%s</span></em></p>'
                        % (annotation_color, header)
                    )
                elif output_language == "RU":
                    if is_condition_note or material_kind:
                        html_data += "<p>%s</p>" % header
                    else:
                        html_data += "<p><em>%s</em></p>" % header

                        if _is_parenthetical_row(row):
                            html_data += "<p></p>"
                elif output_language == "JP":
                    html_data += "<p>%s</p>" % header
                else:
                    html_data += "<p><em>%s</em></p>" % header
            case "action":
                if pending_optional_header is not None:
                    if output_language == "RU":
                        html_data += """
                    <table>
                        <tbody>
                            <tr>
                                <td colspan="1" rowspan="1">
                    """
                        opened_tags.append("addopt")

                    pending_optional_header = None

                seen_dialogue_content = True

                action_text = (
                    "<strong>%s</strong>" % text
                    if (
                        language_preset == "ID"
                        or bool(row.get("bold", False)) and not is_japanese
                    )
                    else text
                )
                action_html = _wrap_with_base_color(
                    action_text,
                    "rgb(255, 255, 255)",
                )

                if is_korean:
                    if last_row_type not in {"blank", "action"}:
                        html_data += "<p></p>"

                    html_data += (
                        '<p><span style="color: %s;"><strong>%s</strong></span></p>'
                        % (KR_WHITE, text)
                    )

                    if next_row_type not in {"blank", "action"}:
                        html_data += "<p></p>"
                elif opened_tags and opened_tags[-1] != "action":
                    # Already inside an optional/choice table; keep the
                    # phrase in that table instead of nesting another one.
                    html_data += """<p>%s</p>""" % action_html
                elif last_row_type == "action":
                    # Continue the current group of speaker-less phrases.
                    html_data += """<p>%s</p>""" % action_html
                else:
                    if is_japanese:
                        html_data += """
                    <table>
                        <tbody>
                            <tr>
                                <td colspan="1" rowspan="1">
                                    <p>%s</p>
                    """ % action_html
                    else:
                        action_gap = (
                            ""
                            if (
                                output_language == "RU"
                                and previous_content_type == "objective"
                            )
                            else "<p></p>"
                        )
                        html_data += """
                    %s
                    <table>
                        <tbody>
                            <tr>
                                <td colspan="1" rowspan="1">
                                    <p>%s</p>
                    """ % (action_gap, action_html)

                    opened_tags.append("action")

                if opened_tags and opened_tags[-1] == "action" and next_row_type != "action":
                    if is_japanese:
                        html_data += """
                                </td>
                            </tr>
                        </tbody>
                    </table>
                    """

                        if next_row_type == "objective":
                            html_data += "<p></p>"
                    else:
                        html_data += """
                                </td>
                            </tr>
                        </tbody>
                    </table>
                    <p></p>
                    """

                    _pop_opened_tag()
            case "blank":
                if (
                    is_japanese
                    and jp_choice_open
                    and next_content_type == "choice_branch"
                ):
                    continue

                had_top_level_choice = bool(opened_tags) and all(
                    tag == "choice_branch" for tag in opened_tags
                )

                if (
                    uses_depth_choices
                    and choice_depth_stack
                    and next_content_type
                    not in {"choice_branch", "choice_flag"}
                ):
                    # A blank line after a group of sibling nested choices only
                    # ends that group; content still belongs to the enclosing
                    # branch.
                    target_depth = (
                        1
                        if (
                            len(choice_depth_stack) > 1
                            and choice_group_stack
                            and choice_group_stack[-1]
                        )
                        else 0
                    )

                    while (
                        len(choice_depth_stack) > target_depth
                        and _close_choice_table()
                    ):
                        pass

                if opened_tags and next_row_type != "choice_flag":
                    last_tag = opened_tags[-1]

                    if not (
                        last_tag == "addopt"
                        and optional_block_open
                        and row_optional
                    ):
                        if last_tag == "choice_branch" and uses_depth_choices:
                            pass
                        else:
                            match last_tag:
                                case "addopt" | "choice_branch" | "action":
                                    html_data += """
                                        </td>
                                    </tr>
                                </tbody>
                            </table>
                            """

                                    _pop_opened_tag()

                add_spacing = next_row_type != "choice_branch"

                if is_korean and (
                    next_content_type in {"choice_branch", "choice_flag"}
                    or kr_meta_table_open
                ):
                    add_spacing = False

                if is_japanese and (
                    next_content_type in {"choice_branch", "choice_flag"}
                    or previous_content_type == "choice_branch"
                    or jp_choice_closed
                ):
                    add_spacing = False

                if is_japanese and next_row_type == "action":
                    add_spacing = False

                if (
                    is_japanese
                    and previous_content_type == "action"
                    and next_content_type != "objective"
                ):
                    add_spacing = False

                if is_japanese and previous_content_type == "objective":
                    add_spacing = False

                if output_language == "RU":
                    if (
                        previous_content_type == "location"
                        and next_content_type == "description"
                    ):
                        add_spacing = False

                    if previous_content_type == "objective":
                        add_spacing = False

                    if (
                        not opened_tags
                        and previous_content_type == "dialogue"
                        and next_content_type in {"choice_flag", "choice_branch"}
                    ):
                        add_spacing = False

                    if (
                        not opened_tags
                        and next_content_type == "dialogue"
                        and (
                            previous_content_type == "choice_branch"
                            or had_top_level_choice
                        )
                    ):
                        add_spacing = False

                    if (
                        lookbehind_index >= 0
                        and previous_content_type == "sub_mission"
                    ):
                        previous_row = classified_dialogue_df.iloc[lookbehind_index]

                        if (
                            not _is_condition_row(
                                previous_row,
                                has_condition_column,
                            )
                            and not _material_condition_kind(previous_row)
                            and _is_parenthetical_row(previous_row)
                        ):
                            add_spacing = False

                if add_spacing:
                    html_data += "<p></p>"

    if kr_meta_table_open:
        html_data += """
                                        </td>
                                    </tr>
                                </tbody>
                            </table>
                            """

    if opened_tags:
        for tag in reversed(opened_tags):
            match tag:
                case "addopt" | "choice_branch" | "action" | "conditional":
                    html_data += """
                                </td>
                            </tr>
                        </tbody>
                    </table>
                    """

                    _pop_opened_tag()

    return html_data


def _literal_newlines_to_breaks(text: str) -> str:
    """Convert literal ``\\n`` sequences from the sheet into HTML breaks."""

    return (
        text.replace("\\r\\n", "<br>")
        .replace("\\n", "<br>")
        .replace("\\r", "<br>")
    )


def prepare_text(
    text: str,
    target_language: str | None = None,
    gender_mode: str | None = None,
) -> str:
    text = _literal_newlines_to_breaks(text)
    text = _replace_color_tags(text)

    if target_language:
        text = _replace_gender_pairs(
            text,
            target_language,
            gender_mode or gender_mode_for(target_language),
        )

    if target_language == "JP":
        text = _replace_japanese_ruby(text)
    elif target_language == "RU":
        # Russian ruby tags can sit after a whole word and before a space.
        text = RUBY_RE.sub(_replace_ruby, text)
        text = RUBY_AFTER_WORD_RE.sub(_replace_ruby_after_word, text)
    else:
        text = RUBY_RE.sub(_replace_ruby, text)

    return text.replace("{NON_BREAK_SPACE}", "&nbsp;")


def _replace_color_tags(text: str) -> str:
    def replace(match: re.Match[str]) -> str:
        hex_value = match.group(1)
        inner_text = match.group(2)

        red = int(hex_value[0:2], 16)
        green = int(hex_value[2:4], 16)
        blue = int(hex_value[4:6], 16)

        if len(hex_value) == 8:
            alpha = int(hex_value[6:8], 16)
        else:
            alpha = 255

        if alpha >= 255:
            color = "rgb(%d, %d, %d)" % (red, green, blue)
        else:
            color = "rgba(%d, %d, %d, %s)" % (
                red,
                green,
                blue,
                round(alpha / 255, 3),
            )

        return '<span style="color: %s;">%s</span>' % (color, inner_text)

    return COLOR_TAG_RE.sub(replace, text)


def _wrap_with_base_color(content: str, base_color: str) -> str:
    """Wrap content in a base color without nesting colored spans.

    The WET editor can lose the outer color after a nested colored span, so
    split the base span around any inline color spans instead.
    """

    parts = COLOR_SPAN_RE.split(content)
    wrapped_parts = []

    for part in parts:
        if not part:
            continue

        if COLOR_SPAN_RE.fullmatch(part):
            wrapped_parts.append(part)
        else:
            wrapped_parts.append(
                '<span style="color: %s;">%s</span>' % (base_color, part)
            )

    return "".join(wrapped_parts)


def _is_gender_pair_token(token: str) -> bool:
    return bool(token) and GENDER_PAIR_RE.sub("", token) == ""


def _is_lone_female_suffix_token(
    source: str,
    start: int,
    token: str,
) -> bool:
    match = LONE_FEMALE_RE.fullmatch(token)

    if match is None:
        return False

    return _is_lone_female_suffix(source, start, match.group(1))


def _is_lone_female_suffix(source: str, start: int, content: str) -> bool:
    if len(content) > GENDER_SUFFIX_MAX_LENGTH:
        return False

    return start > 0 and not source[start - 1].isspace()


def _replace_lone_female(match: re.Match[str]) -> str:
    if not _is_lone_female_suffix(
        match.string,
        match.start(),
        match.group(1),
    ):
        return match.group(0)

    return "/%s" % match.group(1)


def _drop_lone_female(match: re.Match[str]) -> str:
    if not _is_lone_female_suffix(
        match.string,
        match.start(),
        match.group(1),
    ):
        return match.group(0)

    return ""


def _keep_lone_female(match: re.Match[str]) -> str:
    if not _is_lone_female_suffix(
        match.string,
        match.start(),
        match.group(1),
    ):
        return match.group(0)

    return match.group(1)


def gender_mode_for(language: str | None) -> str:
    """Return the preferred gendered content mode for a language."""

    return GENDER_LANGUAGE_PREFERENCES.get(language or "", DEFAULT_GENDER_MODE)


def _auto_gender_value(
    source: str,
    match: re.Match[str],
    language: str,
    mode: str,
) -> str | None:
    """Return the automatic value for a gendered token, if there is one."""

    if not language or mode == GENDER_MODE_NONE:
        return None

    token = match.group(0)

    if _is_gender_pair_token(token):
        return _replace_gender_pairs(token, language, mode)

    if (
        language in GENDER_SUFFIX_LANGUAGES
        and _is_lone_female_suffix_token(source, match.start(), token)
    ):
        content = LONE_FEMALE_RE.fullmatch(token).group(1)

        if mode == GENDER_MODE_MALE:
            return ""
        if mode == GENDER_MODE_FEMALE:
            return content
        return "/%s" % content

    return None


def _replace_gender_pairs(text: str, language: str, mode: str) -> str:
    if mode == GENDER_MODE_NONE:
        return text

    def replace(match: re.Match[str]) -> str:
        if match.group(1) is not None:
            female = match.group(1)
            male = match.group(2)
        else:
            male = match.group(3)
            female = match.group(4)

        replacement = _format_gender_pair(male, female, language, mode)

        if GENDER_PAIR_RE.match(match.string, match.end()):
            replacement += "/"

        return replacement

    text = GENDER_PAIR_RE.sub(replace, text)

    if language in GENDER_SUFFIX_LANGUAGES:
        if mode == GENDER_MODE_MALE:
            text = LONE_FEMALE_RE.sub(_drop_lone_female, text)
        elif mode == GENDER_MODE_FEMALE:
            text = LONE_FEMALE_RE.sub(_keep_lone_female, text)
        else:
            text = LONE_FEMALE_RE.sub(_replace_lone_female, text)

    return text


@dataclass(frozen=True)
class _JPToken:
    surface: str
    pos: str

    @property
    def major(self) -> str:
        return self.pos.split(",")[0]

    @property
    def sub(self) -> str:
        parts = self.pos.split(",")
        return parts[1] if len(parts) > 1 else ""

    @property
    def is_punctuation(self) -> bool:
        return self.major == "記号"

    @property
    def is_bracket(self) -> bool:
        return (
            self.is_punctuation
            and self.sub in {"括弧開", "括弧閉"}
        )

    @property
    def is_function(self) -> bool:
        if self.major in {"助詞", "助動詞", "記号", "空白"}:
            return True

        if self.major in {"動詞", "名詞"} and self.sub == "非自立":
            return True

        return False

    @property
    def is_content(self) -> bool:
        return not self.is_function


@dataclass
class _JPBlock:
    kind: str
    male: list[_JPToken]
    female: list[_JPToken]


_JAPANESE_TOKENIZER = None
_JAPANESE_TOKENIZER_FAILED = False


def _get_japanese_tokenizer():
    global _JAPANESE_TOKENIZER, _JAPANESE_TOKENIZER_FAILED

    if _JAPANESE_TOKENIZER is not None:
        return _JAPANESE_TOKENIZER

    if _JAPANESE_TOKENIZER_FAILED:
        return None

    try:
        from janome.tokenizer import Tokenizer
    except ImportError:
        _JAPANESE_TOKENIZER_FAILED = True
        return None

    _JAPANESE_TOKENIZER = Tokenizer()
    return _JAPANESE_TOKENIZER


def _jp_tokenize(text: str) -> list[_JPToken] | None:
    tokenizer = _get_japanese_tokenizer()

    if tokenizer is None:
        return None

    tokens: list[_JPToken] = []

    for token in tokenizer.tokenize(text):
        jp_token = _JPToken(token.surface, token.part_of_speech)

        if jp_token.major == "接頭詞":
            tokens.append(jp_token)
            continue

        if tokens and tokens[-1].major == "接頭詞":
            tokens[-1] = _JPToken(
                tokens[-1].surface + jp_token.surface,
                jp_token.pos,
            )
        else:
            tokens.append(jp_token)

    return tokens


def _jp_join(tokens: list[_JPToken]) -> str:
    return "".join(token.surface for token in tokens)


def _jp_lcs_pairs(
    male_tokens: list[_JPToken],
    female_tokens: list[_JPToken],
) -> list[tuple[int, int]]:
    """Return matching token index pairs for the longest common subsequence."""

    male_count = len(male_tokens)
    female_count = len(female_tokens)
    lengths = [
        [0] * (female_count + 1)
        for _ in range(male_count + 1)
    ]

    for male_index in range(male_count - 1, -1, -1):
        male_surface = male_tokens[male_index].surface

        for female_index in range(female_count - 1, -1, -1):
            if male_surface == female_tokens[female_index].surface:
                lengths[male_index][female_index] = (
                    1 + lengths[male_index + 1][female_index + 1]
                )
            else:
                lengths[male_index][female_index] = max(
                    lengths[male_index + 1][female_index],
                    lengths[male_index][female_index + 1],
                )

    pairs: list[tuple[int, int]] = []
    male_index = 0
    female_index = 0

    while male_index < male_count and female_index < female_count:
        if (
            male_tokens[male_index].surface
            == female_tokens[female_index].surface
        ):
            pairs.append((male_index, female_index))
            male_index += 1
            female_index += 1
        elif (
            lengths[male_index + 1][female_index]
            >= lengths[male_index][female_index + 1]
        ):
            male_index += 1
        else:
            female_index += 1

    return pairs


def _jp_build_blocks(
    male_tokens: list[_JPToken],
    female_tokens: list[_JPToken],
) -> list[_JPBlock]:
    pairs = _jp_lcs_pairs(male_tokens, female_tokens)
    blocks: list[_JPBlock] = []
    male_index = 0
    female_index = 0

    for pair_male, pair_female in pairs:
        if pair_male > male_index or pair_female > female_index:
            blocks.append(
                _JPBlock(
                    "diff",
                    male_tokens[male_index:pair_male],
                    female_tokens[female_index:pair_female],
                )
            )

        if blocks and blocks[-1].kind == "equal":
            blocks[-1].male.append(male_tokens[pair_male])
            blocks[-1].female.append(female_tokens[pair_female])
        else:
            blocks.append(
                _JPBlock(
                    "equal",
                    [male_tokens[pair_male]],
                    [female_tokens[pair_female]],
                )
            )

        male_index = pair_male + 1
        female_index = pair_female + 1

    if male_index < len(male_tokens) or female_index < len(female_tokens):
        blocks.append(
            _JPBlock(
                "diff",
                male_tokens[male_index:],
                female_tokens[female_index:],
            )
        )

    return blocks


def _jp_move_tokens_left(blocks: list[_JPBlock], index: int) -> int:
    previous = blocks[index - 1] if index > 0 else None

    if previous is None or previous.kind != "equal":
        return 0

    tokens = previous.male
    start = len(tokens) - 1

    while start >= 0 and not tokens[start].is_content:
        start -= 1

    if start < 0:
        return 0

    while start > 0 and tokens[start - 1].major == "接頭詞":
        start -= 1

    moved = tokens[start:]
    previous.male = tokens[:start]
    previous.female = previous.female[:start]
    blocks[index].male = list(moved) + blocks[index].male
    blocks[index].female = list(moved) + blocks[index].female
    return len(moved)


def _jp_move_tokens_right(blocks: list[_JPBlock], index: int) -> int:
    following = blocks[index + 1] if index + 1 < len(blocks) else None

    if following is None or following.kind != "equal":
        return 0

    tokens = following.male
    start = 0

    while start < len(tokens) and not tokens[start].is_content:
        start += 1

    if start >= len(tokens):
        return 0

    end = start + 1

    while (
        end < len(tokens)
        and tokens[end].is_function
        and not tokens[end].is_punctuation
    ):
        end += 1

    moved = tokens[:end]
    following.male = tokens[end:]
    following.female = following.female[end:]
    blocks[index].male = blocks[index].male + list(moved)
    blocks[index].female = blocks[index].female + list(moved)
    return len(moved)


def _jp_absorb_punctuation(blocks: list[_JPBlock], index: int) -> None:
    following = blocks[index + 1] if index + 1 < len(blocks) else None

    if following is None or following.kind != "equal":
        return

    tokens = following.male
    end = 0

    while (
        end < len(tokens)
        and tokens[end].is_punctuation
        and not tokens[end].is_bracket
    ):
        end += 1

    if end == 0:
        return

    moved = tokens[:end]
    following.male = tokens[end:]
    following.female = following.female[end:]
    blocks[index].male = blocks[index].male + list(moved)
    blocks[index].female = blocks[index].female + list(moved)


def _jp_cleanup_blocks(blocks: list[_JPBlock]) -> list[_JPBlock]:
    cleaned: list[_JPBlock] = []

    for block in blocks:
        if block.kind == "equal":
            if block.male:
                cleaned.append(block)
            continue

        if cleaned and cleaned[-1].kind == "diff":
            cleaned[-1].male.extend(block.male)
            cleaned[-1].female.extend(block.female)
        else:
            cleaned.append(block)

    return cleaned


@lru_cache(maxsize = 512)
def _merge_japanese_gender_variants(
    male: str,
    female: str,
    female_first: bool,
) -> str | None:
    """Merge common Japanese text and keep only differing parts in parens."""

    if any(character in male + female for character in "{}<>"):
        return None

    if not male or not female:
        return None

    if (
        difflib.SequenceMatcher(
            None,
            male,
            female,
            autojunk = False,
        ).ratio()
        < JP_GENDER_MERGE_MIN_SIMILARITY
    ):
        return None

    male_tokens = _jp_tokenize(male)
    female_tokens = _jp_tokenize(female)

    if not male_tokens or not female_tokens:
        return None

    blocks = _jp_build_blocks(male_tokens, female_tokens)

    for index, block in enumerate(blocks):
        if block.kind != "diff":
            continue

        empty_side = not block.male or not block.female
        function_only = (
            bool(block.male)
            and bool(block.female)
            and all(token.is_function for token in block.male)
            and all(token.is_function for token in block.female)
        )

        if empty_side or function_only:
            if _jp_move_tokens_left(blocks, index) == 0:
                _jp_move_tokens_right(blocks, index)

        _jp_absorb_punctuation(blocks, index)

        if not block.male or not block.female:
            return None

    blocks = _jp_cleanup_blocks(blocks)

    if (
        "".join(_jp_join(block.male) for block in blocks) != male
        or "".join(_jp_join(block.female) for block in blocks) != female
    ):
        return None

    output: list[str] = []

    for block in blocks:
        if block.kind == "equal":
            output.append(_jp_join(block.male))
        elif female_first:
            output.append(
                "(♀%s ♂%s)"
                % (_jp_join(block.female), _jp_join(block.male))
            )
        else:
            output.append(
                "(♂%s ♀%s)"
                % (_jp_join(block.male), _jp_join(block.female))
            )

    return "".join(output)


def _format_gender_pair(
    male: str,
    female: str,
    language: str,
    mode: str,
) -> str:
    if mode == GENDER_MODE_MALE:
        return male

    if mode == GENDER_MODE_FEMALE:
        return female

    if language == "JP":
        # Japanese gendered words are prefixes to the rest of the phrase, so
        # they are written with explicit symbols instead of a slash.
        merged = _merge_japanese_gender_variants(
            male,
            female,
            mode == GENDER_MODE_FEMALE_FIRST,
        )

        if merged is not None:
            return merged

        if mode == GENDER_MODE_FEMALE_FIRST:
            return "(♀%s ♂%s)" % (female, male)

        return "(♂%s ♀%s)" % (male, female)

    if mode == GENDER_MODE_FEMALE_FIRST:
        return "%s/%s" % (female, male)

    if language not in GENDER_SUFFIX_LANGUAGES:
        return "%s/%s" % (male, female)

    base = _common_prefix(male, female)
    male_suffix = male[len(base):]
    female_suffix = female[len(base):]

    if len(base) < GENDER_BASE_MIN_LENGTH:
        return "%s/%s" % (male, female)

    if (
        male_suffix
        and female_suffix
        and len(base) < GENDER_STEM_MIN_LENGTH
    ):
        return "%s/%s" % (male, female)

    if " " in male or " " in female:
        return "%s/%s" % (male, female)

    if female_suffix.startswith(GENDER_BAD_SUFFIX_STARTS):
        return "%s/%s" % (male, female)

    if not male_suffix and not female_suffix:
        return base

    if not male_suffix:
        return "%s/%s" % (base, female_suffix)

    if not female_suffix:
        return "%s/%s" % (male, female)

    return "%s%s/%s" % (base, male_suffix, female_suffix)


def _common_prefix(first: str, second: str) -> str:
    length = 0

    for first_char, second_char in zip(first, second):
        if first_char != second_char:
            break

        length += 1

    return first[:length]


def _replace_ruby(match: re.Match[str]) -> str:
    base_text = html.escape(match.group(1) + match.group(3))
    ruby_text = html.escape(match.group(2))

    return """<custom-ruby data-ruby="%s|%s"></custom-ruby>""" % (base_text, ruby_text)


def _replace_ruby_after_word(match: re.Match[str]) -> str:
    base_text = html.escape(match.group(1))
    ruby_text = html.escape(match.group(2))

    return """<custom-ruby data-ruby="%s|%s"></custom-ruby>""" % (
        base_text,
        ruby_text,
    )


def _is_kanji(character: str) -> bool:
    return (
        "\u3400" <= character <= "\u4dbf"
        or "\u4e00" <= character <= "\u9fff"
    )


def _is_hiragana(character: str) -> bool:
    return "\u3040" <= character <= "\u309f"


def _is_katakana(character: str) -> bool:
    return (
        "\u30a0" <= character <= "\u30ff"
        or "\u31f0" <= character <= "\u31ff"
    )


def _japanese_ruby_span(
    text: str,
    start: int,
    end: int,
) -> tuple[int, int] | None:
    """Return the base span around a Japanese ruby tag."""

    before = text[start - 1] if start > 0 else ""
    after = text[end] if end < len(text) else ""

    if _is_kanji(before) and _is_kanji(after):
        span_start = start

        while span_start > 0 and _is_kanji(text[span_start - 1]):
            span_start -= 1

        span_end = end

        while span_end < len(text) and _is_kanji(text[span_end]):
            span_end += 1

        return span_start, span_end

    if _is_katakana(before) and _is_katakana(after):
        span_start = start

        while span_start > 0 and _is_katakana(text[span_start - 1]):
            span_start -= 1

        span_end = end

        while span_end < len(text) and _is_katakana(text[span_end]):
            span_end += 1

        return span_start, span_end

    if _is_kanji(after) or _is_katakana(after):
        checker = _is_kanji if _is_kanji(after) else _is_katakana
        span_end = end

        while span_end < len(text) and checker(text[span_end]):
            span_end += 1

        return start, span_end

    if _is_kanji(before) or _is_katakana(before):
        checker = _is_kanji if _is_kanji(before) else _is_katakana
        span_start = start

        while span_start > 0 and checker(text[span_start - 1]):
            span_start -= 1

        return span_start, start

    if _is_hiragana(before) and _is_hiragana(after):
        span_start = start
        particles = set("はがをにでとへのもやか")

        while span_start > 0 and _is_hiragana(text[span_start - 1]):
            if text[span_start - 1] in particles:
                break

            span_start -= 1

        # Include a kanji stem in front of a hiragana word (e.g. 美しい).
        while span_start > 0 and _is_kanji(text[span_start - 1]):
            span_start -= 1

        span_end = end

        while span_end < len(text) and _is_hiragana(text[span_end]):
            span_end += 1

        return span_start, span_end

    return None


def _replace_japanese_ruby(text: str) -> str:
    result = []
    last_index = 0

    for match in RUBY_TAG_RE.finditer(text):
        span = _japanese_ruby_span(text, match.start(), match.end())

        if span is None:
            continue

        span_start, span_end = span

        if span_start < last_index:
            continue

        base_text = (
            text[span_start:match.start()]
            + text[match.end():span_end]
        )
        ruby_text = match.group(1)
        result.append(text[last_index:span_start])
        result.append(
            '<custom-ruby data-ruby="%s|%s"></custom-ruby>'
            % (html.escape(base_text), html.escape(ruby_text))
        )
        last_index = max(span_end, match.end())

    result.append(text[last_index:])
    return "".join(result)


def _variable_context(source: str, start: int) -> str:
    raw_before = source[:start]

    if not raw_before:
        return ""

    # Only show context when the placeholder is attached directly to the
    # preceding text (no space) and is not directly after another placeholder.
    if raw_before[-1].isspace() or raw_before.endswith("}"):
        return ""

    before = VARIABLE_RE.sub(" ", raw_before).rstrip()

    if not before:
        return ""

    match = re.search(r"(\S+)$", before)

    if match is None:
        return ""

    context = re.sub(r"^[\W_]+|[\W_]+$", "", match.group(1))

    if len(context) > 30:
        context = "…" + context[-30:]

    return context


def _variable_suffix_context(source: str, end: int) -> str:
    """Return the word attached after a placeholder, for prefix-style tokens."""

    raw_after = source[end:]

    if not raw_after or raw_after[0].isspace():
        return ""

    after = VARIABLE_RE.sub(" ", raw_after).lstrip()

    if not after:
        return ""

    match = re.match(r"(\S+)", after)

    if match is None:
        return ""

    context = re.sub(r"^[\W_]+|[\W_]+$", "", match.group(1))

    if len(context) > 30:
        context = context[:30] + "…"

    return context


def _localize_material_condition(
    header: str,
    field_label_map: dict[str, str],
    material_map: dict[str, str],
) -> str:
    """Prefill ``(Obtain "X")`` / ``(Submit "X")`` headers from the glossary."""

    match = MATERIAL_CONDITION_RE.match(header)

    if match is None:
        return ""

    localized_verb = field_label_map.get(match.group(1))

    if not localized_verb:
        return ""

    body = match.group(2)
    names = QUOTED_NAME_RE.findall(body)

    if not names or any(name not in material_map for name in names):
        return ""

    localized_body = QUOTED_NAME_RE.sub(
        lambda quoted: '"%s"' % material_map[quoted.group(1)],
        body,
    )

    return "(%s %s)" % (localized_verb, localized_body)


def _localize_compound_location(
    header: str,
    location_map: dict[str, str],
    language: str | None = None,
) -> str:
    """Translate ``Region, Subarea`` headers part by part when all parts match."""

    parts = [part.strip() for part in header.split(",")]

    if len(parts) < 2:
        return ""

    localized_parts = []

    for part in parts:
        localized = location_map.get(part)

        if not localized:
            return ""

        localized_parts.append(localized)

    if language == "JP":
        # Japanese location names put the broader area first and are separated
        # by a space rather than a comma.
        localized_parts.reverse()
        return " ".join(localized_parts)

    return ", ".join(localized_parts)


def _use_fullwidth_colon(text: str) -> str:
    """Replace the first colon and its trailing spaces with a full-width colon."""

    return re.sub(r"[:：]\s*", "：", text, count=1)


def _strip_condition_parens(header: str) -> str:
    """Drop a surrounding pair of parentheses, including malformed ones."""

    text = header.strip()

    if text.startswith("("):
        text = text[1:].lstrip()

    if text.endswith(")"):
        text = text[:-1].rstrip()

    return text


def _normalize_condition_header(header: str) -> str:
    """Wrap condition headers that have mismatched parentheses."""

    text = header.strip()

    if not text or not (text.startswith("(") or text.endswith(")")):
        return text

    return "(%s)" % _strip_condition_parens(text)


def _localize_talk_to_header(
    header: str,
    field_label_map: dict[str, str],
    speaker_map: dict[str, str],
    language: str | None,
) -> str:
    """Localize ``Dialogue: Talk to <name>`` with the name translated."""

    match = TALK_TO_RE.match(header)

    if match is None:
        return ""

    prefix = normalize_name(match.group(1))
    name = match.group(2).strip()
    template = field_label_map.get("%s: Talk to" % prefix)

    if not template:
        canonical_prefix = (
            "Optional Dialogue"
            if prefix.casefold().startswith("optional")
            else "Dialogue"
        )
        template = field_label_map.get("%s: Talk to" % canonical_prefix)

    if not template:
        return ""

    matched_name, name_suffix = _match_speaker_name(name, speaker_map)
    localized_name = speaker_map.get(matched_name, "")

    if language == "RU" or not localized_name:
        # Russian names need a different grammatical case, so the source name
        # is left for the editor to adjust.
        return "%s %s" % (template, name)

    if "{name}" in template:
        localized = template.replace("{name}", localized_name)
    elif "\u3000" in template:
        # Templates can use an ideographic space as the name slot.
        localized = template.replace("\u3000", localized_name, 1)
    elif language == "JP" and " " in template:
        head, tail = template.rsplit(" ", 1)
        localized = "%s%s%s" % (head, localized_name, tail)
    elif language == "KR":
        # Korean puts the name before the 와/과 particle.
        for particle in ("와/과", "과/와"):
            index = template.find(particle)

            if index > 0:
                localized = (
                    template[:index] + localized_name + template[index:]
                )
                break
        else:
            localized = "%s %s" % (template, localized_name)
    elif language == "CHS" and " " in template:
        # Chinese templates mark the name slot with a space.
        index = template.find(" ")
        localized = template[:index] + localized_name + template[index + 1:]
    else:
        localized = "%s %s" % (template, localized_name)

    if name_suffix:
        localized = "%s %s" % (localized, name_suffix)

    return localized


def _match_speaker_name(
    name: str,
    speaker_map: dict[str, str],
) -> tuple[str, str]:
    """Split ``Anastasya again`` into a known name and its trailing words."""

    normalized = normalize_name(name)

    if normalized in speaker_map:
        return normalized, ""

    best = ""

    for candidate in speaker_map:
        if normalized.startswith(candidate + " ") and len(candidate) > len(best):
            best = candidate

    if not best:
        return "", normalized

    return best, normalized[len(best):].strip()


def _localize_header_prefix(
    header: str, field_label_map: dict[str, str]
) -> str:
    """Replace the longest known English prefix with its translation.

    The glossary can hold both ``Optional Dialogue`` and the more specific
    ``Optional Dialogue: Talk to``, so the longest matching entry wins.
    """

    best_key = ""
    best_value = ""

    for key, localized in field_label_map.items():
        if not key or not localized:
            continue

        if header == key:
            return localized

        if not header.startswith(key):
            continue

        if header[len(key)] not in ":： ":
            continue

        if len(key) > len(best_key):
            best_key = key
            best_value = localized

    if not best_key:
        return ""

    remainder = header[len(best_key):]

    if remainder[:1] in {":", "："}:
        if best_value.endswith((":", "：")):
            remainder = remainder[1:]
        elif remainder[1:2] not in {" ", ""}:
            remainder = remainder[0] + " " + remainder[1:]

    return "%s%s" % (best_value, remainder)


def _prepare_frame(dialogue_df: pd.DataFrame) -> pd.DataFrame:
    frame = dialogue_df.copy()

    if "type" in frame.columns:
        frame = frame.drop(columns=["type"])

    for column in ("header", "text"):
        if column not in frame.columns:
            frame[column] = ""

    if "bold" in frame.columns:
        bold_values = frame["bold"].fillna(False).astype(bool).reset_index(drop=True)
    else:
        bold_values = pd.Series(False, index=range(len(frame)), dtype=bool)

    if "conditional" in frame.columns:
        conditional_values = (
            frame["conditional"].fillna("").astype(str).reset_index(drop=True)
        )
    else:
        conditional_values = None

    if "optional" in frame.columns:
        optional_values = (
            frame["optional"].fillna("").astype(str).reset_index(drop=True)
        )
    else:
        optional_values = None

    frame = frame[["header", "text"]].fillna("").astype(str)
    frame = frame.reset_index(drop=True)
    frame["bold"] = bold_values

    if conditional_values is not None:
        frame["conditional"] = conditional_values

    if optional_values is not None:
        frame["optional"] = optional_values

    frame.insert(0, "type", "")

    return frame
