import unittest

import pandas as pd

from utils import quest_format


DIALOGUE_ROWS = {
    "header": [
        "Quest Objectives",
        "Quest Objective",
        "Quest Description",
        "Katheryne",
        "Jeht",
        "Traveler",
        "(If you talked to Katheryne, the quest starts)",
        "Treasure Street, Sumeru",
        "Optional Dialogue: Talk to Jeht again",
        "Choice",
        "1. Traveler",
        "2.1. Traveler",
        "",
        "Missing Translation",
    ],
    "text": [
        "",
        "Objective line",
        "Description line",
        "Hello {NICKNAME}",
        "Hi there",
        "Choice text",
        "",
        "",
        "",
        "",
        "First choice",
        "Nested choice",
        "Narration",
        "",
    ],
}


class ClassifyRowTests(unittest.TestCase):
    def test_recognizes_every_row_type(self) -> None:
        cases = [
            (("Quest Description", "text"), "description"),
            (("Quest Objective", "text"), "objective"),
            (("1.0", "text"), "objective"),
            (("Missing Translation", ""), "missing"),
            (("Optional Text: Something", ""), "addopt"),
            (("Additional Dialogue: Talk to Someone", ""), "addopt"),
            (("(Optional: Talk to Someone)", ""), "addopt"),
            (("An additional note about the quest", ""), "sub_mission"),
            (("An additional Quest Objective will appear", ""), "objective"),
            (("Choice", ""), "choice_flag"),
            (("1. Traveler", "text"), "choice_branch"),
            (("2.1. Traveler", "text"), "choice_branch"),
            (("Treasure Street, Sumeru", ""), "location"),
            (("Katheryne", "Hello"), "dialogue"),
            (("(If you talked to Katheryne)", ""), "sub_mission"),
            (("(If you talked to Katheryne, the quest starts)", ""), "sub_mission"),
            (("Quest Objectives", ""), "sub_mission"),
            (("", "Narration"), "action"),
            (("", ""), "blank"),
        ]

        for (header, text), expected in cases:
            with self.subTest(header=header, text=text):
                self.assertEqual(quest_format.classify_row(header, text), expected)


class ClassifyDialogueTests(unittest.TestCase):
    def _classify(self, prompt_variables: bool = True) -> quest_format.ClassificationResult:
        return quest_format.classify_dialogue(
            pd.DataFrame(DIALOGUE_ROWS),
            speaker_map = {"Jeht": "Джехт"},
            prompt_variables = prompt_variables,
            prompt_headers = True,
        )

    def test_assigns_types_and_normalizes_choice_speakers(self) -> None:
        result = self._classify()

        self.assertEqual(
            result.df["type"].tolist(),
            [
                "sub_mission",
                "objective",
                "description",
                "dialogue",
                "dialogue",
                "dialogue",
                "sub_mission",
                "location",
                "addopt",
                "choice_flag",
                "choice_branch",
                "choice_branch",
                "action",
                "missing",
            ],
        )
        self.assertEqual(result.df.iloc[10]["header"], "Traveler")
        self.assertEqual(result.df.iloc[11]["header"], "Traveler")

    def test_groups_prompts_and_auto_localizes_special_speakers(self) -> None:
        result = self._classify()

        self.assertEqual(set(result.prompts["speakers"]), {"Katheryne", "Traveler", "Jeht"})
        self.assertIn("(If you talked to Katheryne, the quest starts)", result.prompts["conditions"])
        self.assertIn("Quest Objectives", result.prompts["conditions"])
        self.assertIn("Optional Dialogue: Talk to Jeht again", result.prompts["optional"])
        self.assertIn("Treasure Street, Sumeru", result.prompts["locations"])
        self.assertEqual(
            result.prompts["labels"],
            {"Quest Objective": 1, "Quest Description": 1},
        )
        self.assertEqual(result.auto_localized, {"Jeht": "Джехт"})
        self.assertEqual(result.defaults["speakers"]["Jeht"], "Джехт")
        self.assertEqual(result.defaults["speakers"]["Katheryne"], "Katheryne")
        self.assertEqual(result.df.iloc[4]["header"], "Jeht")

        quest_format.apply_translations(result.df, {}, result.defaults)
        self.assertEqual(result.df.iloc[4]["header"], "Джехт")

    def test_variables_are_optional(self) -> None:
        result = self._classify(prompt_variables = True)
        self.assertIn("{NICKNAME}", result.prompts["variables"])

        result_without_variables = self._classify(prompt_variables = False)
        self.assertEqual(result_without_variables.prompts["variables"], {})

    def test_gendered_options_and_nickname_are_prompted(self) -> None:
        result = quest_format.classify_dialogue(
            pd.DataFrame(
                {
                    "header": ["Paimon"],
                    "text": ["Hello {NICKNAME}, {M#he}{F#she} is here."],
                }
            ),
            prompt_variables = True,
            prompt_headers = False,
        )

        self.assertIn("{NICKNAME}", result.prompts["variables"])
        self.assertIn("{M#he}{F#she}", result.prompts["variables"])

    def test_variable_context_is_collected(self) -> None:
        result = quest_format.classify_dialogue(
            pd.DataFrame({"header": ["Paimon"], "text": ["прибыл{F#а}"]}),
            prompt_variables = True,
            prompt_headers = False,
        )

        self.assertEqual(result.variable_contexts["{F#а}"], "прибыл")

        no_context = quest_format.classify_dialogue(
            pd.DataFrame({"header": ["Paimon"], "text": ["{NICKNAME}, hello"]}),
            prompt_variables = True,
            prompt_headers = False,
        )

        self.assertEqual(no_context.variable_contexts["{NICKNAME}"], "")

        previous_token = quest_format.classify_dialogue(
            pd.DataFrame(
                {
                    "header": ["Paimon"],
                    "text": ["ты{M#он}{F#она},{F#оставившая}"],
                }
            ),
            prompt_variables = True,
            prompt_headers = False,
        )

        self.assertEqual(
            previous_token.variable_contexts["{M#он}{F#она}"],
            "ты",
        )
        self.assertEqual(previous_token.variable_contexts["{F#оставившая}"], "")

        spaced = quest_format.classify_dialogue(
            pd.DataFrame({"header": ["Paimon"], "text": ["ты {F#а}"]}),
            prompt_variables = True,
            prompt_headers = False,
        )

        self.assertEqual(spaced.variable_contexts["{F#а}"], "")

        attached = quest_format.classify_dialogue(
            pd.DataFrame({"header": ["Paimon"], "text": ["ты{F#а}"]}),
            prompt_variables = True,
            prompt_headers = False,
        )

        self.assertEqual(attached.variable_contexts["{F#а}"], "ты")

    def test_nickname_uses_localized_traveler_name(self) -> None:
        result = quest_format.classify_dialogue(
            pd.DataFrame({"header": ["Paimon"], "text": ["Hello {NICKNAME}!"]}),
            speaker_map = {"Traveler": "Путешественник/ца"},
            prompt_variables = True,
            prompt_headers = False,
        )

        self.assertEqual(
            result.defaults["variables"]["{NICKNAME}"],
            "Путешественник/ца",
        )
        self.assertIn("{NICKNAME}", result.prompts["variables"])

        quest_format.apply_translations(result.df, {}, result.defaults)
        self.assertEqual(
            result.df.iloc[0]["text"],
            "Hello Путешественник/ца!",
        )

    def test_nickname_inside_combined_token_uses_traveler_name(self) -> None:
        result = quest_format.classify_dialogue(
            pd.DataFrame(
                {
                    "header": ["Paimon"],
                    "text": ["{NICKNAME}{M#he}{F#she}"],
                }
            ),
            speaker_map = {"Traveler": "Путешественник/ца"},
            prompt_variables = True,
            prompt_headers = False,
        )

        self.assertEqual(
            result.defaults["variables"]["{NICKNAME}{M#he}{F#she}"],
            "Путешественник/ца{M#he}{F#she}",
        )

    def test_english_nickname_defaults_to_traveler(self) -> None:
        result = quest_format.classify_dialogue(
            pd.DataFrame({"header": ["Paimon"], "text": ["Hello {NICKNAME}!"]}),
            speaker_map = {},
            target_language = "EN",
            prompt_variables = True,
            prompt_headers = False,
        )

        self.assertEqual(
            result.defaults["variables"]["{NICKNAME}"],
            "Traveler",
        )

        quest_format.apply_translations(result.df, {}, result.defaults)
        self.assertEqual(
            result.df.iloc[0]["text"],
            "Hello Traveler!",
        )

    def test_english_nickname_prefers_a_speaker_map_value(self) -> None:
        result = quest_format.classify_dialogue(
            pd.DataFrame({"header": ["Paimon"], "text": ["Hello {NICKNAME}!"]}),
            speaker_map = {"Traveler": "Player"},
            target_language = "EN",
            prompt_variables = True,
            prompt_headers = False,
        )

        self.assertEqual(
            result.defaults["variables"]["{NICKNAME}"],
            "Player",
        )

    def test_nickname_stays_unchanged_without_traveler_name(self) -> None:
        result = quest_format.classify_dialogue(
            pd.DataFrame({"header": ["Paimon"], "text": ["Hello {NICKNAME}!"]}),
            prompt_variables = True,
            prompt_headers = False,
        )

        self.assertEqual(result.defaults["variables"]["{NICKNAME}"], "{NICKNAME}")

    def test_german_gender_pairs_are_prefilled_in_variable_prompts(self) -> None:
        result = quest_format.classify_dialogue(
            pd.DataFrame(
                {
                    "header": ["Paimon"],
                    "text": ["{F#Die Beraterin}{M#Der Berater}"],
                }
            ),
            target_language = "DE",
            prompt_variables = True,
            prompt_headers = False,
        )

        token = "{F#Die Beraterin}{M#Der Berater}"

        self.assertIn(token, result.prompts["variables"])
        self.assertEqual(
            result.defaults["variables"][token],
            "Der Berater/Die Beraterin",
        )

    def test_german_gender_pairs_are_prompted_for_other_languages(self) -> None:
        result = quest_format.classify_dialogue(
            pd.DataFrame(
                {
                    "header": ["Paimon"],
                    "text": ["{F#Die Beraterin}{M#Der Berater}"],
                }
            ),
            target_language = "KR",
            prompt_variables = True,
            prompt_headers = False,
        )

        token = "{F#Die Beraterin}{M#Der Berater}"

        self.assertIn(token, result.prompts["variables"])
        self.assertEqual(
            result.defaults["variables"][token],
            "Der Berater/Die Beraterin",
        )

    def test_shortened_gender_languages_prefill_pair_prompts(self) -> None:
        for language in ("RU", "FR", "ES"):
            result = quest_format.classify_dialogue(
                pd.DataFrame(
                    {
                        "header": ["Paimon"],
                        "text": ["{M#Путешественник}{F#Путешественница}"],
                    }
                ),
                target_language = language,
                gender_mode = quest_format.GENDER_MODE_MALE_FIRST,
                prompt_variables = True,
                prompt_headers = False,
            )

            token = "{M#Путешественник}{F#Путешественница}"

            self.assertIn(token, result.prompts["variables"])
            self.assertEqual(
                result.defaults["variables"][token],
                "Путешественник/ца",
            )

    def test_optional_prefix_uses_field_label_translation(self) -> None:
        result = quest_format.classify_dialogue(
            pd.DataFrame(
                {
                    "header": ["Optional Dialogue: Talk to Anastasya"],
                    "text": [""],
                }
            ),
            field_label_map = {"Optional Dialogue": "Необязательный диалог"},
            prompt_variables = False,
            prompt_headers = True,
        )

        self.assertEqual(
            result.defaults["optional"]["Optional Dialogue: Talk to Anastasya"],
            "Необязательный диалог: Talk to Anastasya",
        )
        self.assertIn(
            "Optional Dialogue: Talk to Anastasya",
            result.prompts["optional"],
        )

        no_prefix = quest_format.classify_dialogue(
            pd.DataFrame(
                {
                    "header": ["Optional Dialogue: Talk to Anastasya"],
                    "text": [""],
                }
            ),
            prompt_variables = False,
            prompt_headers = True,
        )

        self.assertEqual(
            no_prefix.defaults["optional"]["Optional Dialogue: Talk to Anastasya"],
            "Optional Dialogue: Talk to Anastasya",
        )

    def test_optional_prefix_prefers_the_longest_match(self) -> None:
        result = quest_format.classify_dialogue(
            pd.DataFrame(
                {
                    "header": ["Optional Dialogue: Talk to Anastasya"],
                    "text": [""],
                }
            ),
            field_label_map = {
                "Optional Dialogue": "Необязательный диалог",
                "Optional Dialogue: Talk to": (
                    "Необязательный диалог: Поговорите с"
                ),
            },
            prompt_variables = False,
            prompt_headers = True,
        )

        self.assertEqual(
            result.defaults["optional"]["Optional Dialogue: Talk to Anastasya"],
            "Необязательный диалог: Поговорите с Anastasya",
        )

    def test_dialogue_talk_to_header_uses_the_specific_label(self) -> None:
        result = quest_format.classify_dialogue(
            pd.DataFrame(
                {
                    "header": ["Dialogue: Talk to Anastasya"],
                    "text": [""],
                }
            ),
            field_label_map = {
                "Dialogue": "Диалог",
                "Dialogue: Talk to": "Диалог: Поговорите с",
            },
            speaker_map = {"Anastasya": "Анастасия"},
            target_language = "RU",
            prompt_variables = False,
            prompt_headers = True,
        )

        self.assertEqual(
            result.defaults["conditions"]["Dialogue: Talk to Anastasya"],
            "Диалог: Поговорите с Anastasya",
        )

        quest_format.apply_translations(result.df, {}, result.defaults)
        self.assertEqual(
            result.df.iloc[0]["header"],
            "Диалог: Поговорите с Anastasya",
        )

    def test_spanish_dialogue_talk_to_header_translates_the_name(self) -> None:
        result = quest_format.classify_dialogue(
            pd.DataFrame(
                {
                    "header": ["Dialogue: Talk to Anastasya"],
                    "text": [""],
                }
            ),
            field_label_map = {"Dialogue: Talk to": "Diálogo: Habla con"},
            speaker_map = {"Anastasya": "Anastasia"},
            target_language = "ES",
            prompt_variables = False,
            prompt_headers = True,
        )

        self.assertEqual(
            result.defaults["conditions"]["Dialogue: Talk to Anastasya"],
            "Diálogo: Habla con Anastasia",
        )

    def test_obtain_and_submit_conditions_use_materials(self) -> None:
        result = quest_format.classify_dialogue(
            pd.DataFrame(
                {
                    "header": [
                        '(Obtain "Blue Key")',
                        '(Submit "Blue Key" and "White Key")',
                    ],
                    "text": ["", ""],
                }
            ),
            field_label_map = {
                "Obtain": "Получено",
                "Submit": "Используйте",
            },
            material_map = {
                "Blue Key": "Синий ключ",
                "White Key": "Белый ключ",
            },
            prompt_variables = False,
            prompt_headers = True,
        )

        self.assertEqual(
            result.defaults["conditions"]['(Obtain "Blue Key")'],
            '(Получено "Синий ключ")',
        )
        self.assertEqual(
            result.defaults["conditions"][
                '(Submit "Blue Key" and "White Key")'
            ],
            '(Используйте "Синий ключ" and "Белый ключ")',
        )

    def test_material_condition_needs_every_material(self) -> None:
        result = quest_format.classify_dialogue(
            pd.DataFrame(
                {"header": ['(Obtain "Red Key")'], "text": [""]}
            ),
            field_label_map = {"Obtain": "Получено"},
            material_map = {"Blue Key": "Синий ключ"},
            prompt_variables = False,
            prompt_headers = True,
        )

        self.assertEqual(
            result.defaults["conditions"]['(Obtain "Red Key")'],
            '(Obtain "Red Key")',
        )

    def test_prefills_location_and_field_label_translations(self) -> None:
        result = quest_format.classify_dialogue(
            pd.DataFrame(DIALOGUE_ROWS),
            speaker_map = {"Jeht": "Джехт"},
            location_map = {"Treasure Street, Sumeru": "Улица Сокровищ, Сумеру"},
            field_label_map = {
                "Quest Objective": "Цель задания",
                "Quest Description": "Описание задания",
            },
            prompt_variables = False,
            prompt_headers = True,
        )

        self.assertEqual(
            result.defaults["locations"]["Treasure Street, Sumeru"],
            "Улица Сокровищ, Сумеру",
        )
        self.assertEqual(result.defaults["labels"]["Quest Objective"], "Цель задания")
        self.assertEqual(result.defaults["labels"]["Quest Description"], "Описание задания")

        quest_format.apply_translations(result.df, {}, result.defaults)
        headers = set(result.df["header"])

        self.assertIn("Улица Сокровищ, Сумеру", headers)
        self.assertIn("Цель задания", headers)
        self.assertIn("Описание задания", headers)

    def test_compound_location_is_translated_part_by_part(self) -> None:
        result = quest_format.classify_dialogue(
            pd.DataFrame({"header": ["Wavechaser Plain, Nod-Krai"], "text": [""]}),
            location_map = {
                "Wavechaser Plain": "Равнина Волногона",
                "Nod-Krai": "Нод-Край",
            },
            prompt_headers = True,
        )

        self.assertEqual(
            result.defaults["locations"]["Wavechaser Plain, Nod-Krai"],
            "Равнина Волногона, Нод-Край",
        )

    def test_compound_location_needs_every_part(self) -> None:
        result = quest_format.classify_dialogue(
            pd.DataFrame({"header": ["Wavechaser Plain, Nod-Krai"], "text": [""]}),
            location_map = {"Wavechaser Plain": "Равнина Волногона"},
            prompt_headers = True,
        )

        self.assertEqual(
            result.defaults["locations"]["Wavechaser Plain, Nod-Krai"],
            "Wavechaser Plain, Nod-Krai",
        )

    def test_location_key_without_comma_is_classified_as_location(self) -> None:
        result = quest_format.classify_dialogue(
            pd.DataFrame({"header": ["Snezhnaya"], "text": [""]}),
            location_map = {"Snezhnaya": "Снежная"},
            location_keys = {"Snezhnaya"},
            prompt_variables = False,
            prompt_headers = True,
        )

        self.assertEqual(result.df.iloc[0]["type"], "location")
        self.assertEqual(result.defaults["locations"]["Snezhnaya"], "Снежная")
        self.assertIn("Snezhnaya", result.prompts["locations"])

        quest_format.apply_translations(result.df, {}, result.defaults)
        self.assertEqual(result.df.iloc[0]["header"], "Снежная")

    def test_location_map_keys_are_used_without_explicit_keys(self) -> None:
        result = quest_format.classify_dialogue(
            pd.DataFrame({"header": ["Snezhnaya"], "text": [""]}),
            location_map = {"Snezhnaya": "Снежная"},
            prompt_variables = False,
            prompt_headers = True,
        )

        self.assertEqual(result.df.iloc[0]["type"], "location")
        self.assertEqual(result.defaults["locations"]["Snezhnaya"], "Снежная")

    def test_classifying_twice_replaces_the_type_column(self) -> None:
        result = self._classify()
        second_result = quest_format.classify_dialogue(result.df, speaker_map = {"Jeht": "Джехт"})

        self.assertIn("type", second_result.df.columns)
        self.assertEqual(list(second_result.df.columns).count("type"), 1)

    def test_disabling_header_prompts_uses_defaults_without_a_dialog(self) -> None:
        result = quest_format.classify_dialogue(
            pd.DataFrame({"header": ["Katheryne", "Jeht"], "text": ["Hello", "Hi"]}),
            speaker_map = {"Jeht": "Джехт"},
            prompt_variables = False,
            prompt_headers = False,
        )

        self.assertFalse(result.has_prompts)
        self.assertEqual(result.df.iloc[0]["header"], "Katheryne")
        self.assertEqual(result.df.iloc[1]["header"], "Jeht")
        self.assertEqual(result.defaults["speakers"]["Jeht"], "Джехт")

        quest_format.apply_translations(result.df, {}, result.defaults)
        self.assertEqual(result.df.iloc[1]["header"], "Джехт")


class ApplyTranslationsTests(unittest.TestCase):
    def test_replaces_headers_without_touching_prose(self) -> None:
        result = quest_format.classify_dialogue(
            pd.DataFrame({"header": ["Paimon"], "text": ["Paimon said hello."]}),
            prompt_variables = False,
        )

        quest_format.apply_translations(
            result.df,
            {"speakers": {"Paimon": "Паймон"}},
        )

        self.assertEqual(result.df.iloc[0]["header"], "Паймон")
        self.assertEqual(result.df.iloc[0]["text"], "Paimon said hello.")

    def test_applies_grouped_headers_and_variables(self) -> None:
        result = quest_format.classify_dialogue(pd.DataFrame(DIALOGUE_ROWS))

        quest_format.apply_translations(
            result.df,
            {
                "speakers": {"Katheryne": "Катерина", "Traveler": "Путешественник"},
                "conditions": {"(If you talked to Katheryne, the quest starts)": "(Если поговорить с Катериной)"},
                "optional": {"Optional Dialogue: Talk to Jeht again": "Необязательный диалог: снова поговорите с Джехт"},
                "locations": {"Treasure Street, Sumeru": "Улица Сокровищ, Сумеру"},
                "labels": {"Quest Objective": "Задание", "Quest Description": "Описание задания"},
                "variables": {"{NICKNAME}": "{ИМЯ}"},
            },
        )

        headers = result.df["header"].tolist()
        self.assertIn("Катерина", headers)
        self.assertIn("Путешественник", headers)
        self.assertIn("Задание", headers)
        self.assertIn("Описание задания", headers)
        self.assertIn("(Если поговорить с Катериной)", headers)
        self.assertIn("Необязательный диалог: снова поговорите с Джехт", headers)
        self.assertIn("Улица Сокровищ, Сумеру", headers)
        self.assertIn("Hello {ИМЯ}", result.df["text"].tolist())

    def test_empty_translation_keeps_original_value(self) -> None:
        result = quest_format.classify_dialogue(
            pd.DataFrame({"header": ["Paimon"], "text": ["Hello"]}),
            prompt_variables = False,
        )

        quest_format.apply_translations(result.df, {"speakers": {"Paimon": "   "}})

        self.assertEqual(result.df.iloc[0]["header"], "Paimon")


class FormattingTests(unittest.TestCase):
    def test_format_objective_ignores_rows_without_header(self) -> None:
        objective_df = pd.DataFrame(
            {"header": ["1", "2", ""], "text": ["One", "Two", "Ignored"]}
        )

        self.assertEqual(
            quest_format.format_objective(objective_df),
            "<ol><li><p>One</p></li><li><p>Two</p></li></ol>",
        )

    def test_format_objective_converts_literal_newlines_to_breaks(self) -> None:
        objective_df = pd.DataFrame(
            {"header": ["1"], "text": [r"First line\nSecond line"]}
        )

        self.assertEqual(
            quest_format.format_objective(objective_df),
            "<ol><li><p>First line<br>Second line</p></li></ol>",
        )

    def test_format_objective_puts_the_description_before_the_list(self) -> None:
        objective_df = pd.DataFrame(
            {
                "header": ["Quest Description", "1", "2"],
                "text": ["Description line", "One", "Two"],
            }
        )

        output = quest_format.format_objective(
            objective_df,
            target_language = "RU",
            field_label_map = {"Quest Description": "Описание задания"},
        )

        self.assertLess(
            output.find("Описание задания"),
            output.find("<ol>"),
        )
        self.assertLess(output.find("<ol>"), output.find("One"))
        self.assertIn("Description line", output)
        self.assertIn("<li><p>Two</p></li>", output)

    def test_format_objective_nests_sub_objectives_in_unordered_list(self) -> None:
        objective_df = pd.DataFrame(
            {
                "header": ["1", "2", "2.1", "2.2", "3"],
                "text": ["One", "Two", "Two A", "Two B", "Three"],
            }
        )

        self.assertEqual(
            quest_format.format_objective(objective_df),
            "<ol><li><p>One</p></li><li><p>Two</p>"
            "<ul><li><p>Two A</p></li><li><p>Two B</p></li></ul>"
            "</li><li><p>Three</p></li></ol>",
        )

    def test_format_objective_treats_dot_zero_as_top_level(self) -> None:
        objective_df = pd.DataFrame(
            {"header": ["1.0", "2.0"], "text": ["One", "Two"]}
        )

        output = quest_format.format_objective(objective_df)

        self.assertNotIn("<ul>", output)
        self.assertEqual(
            output,
            "<ol><li><p>One</p></li><li><p>Two</p></li></ol>",
        )

    def test_format_dialogue_uses_the_selected_preset(self) -> None:
        result = quest_format.classify_dialogue(
            pd.DataFrame({"header": ["Katheryne"], "text": ["Hello"]}),
            prompt_variables = False,
            prompt_headers = False,
        )

        english_output = quest_format.format_dialogue(result.df, "EN")
        russian_output = quest_format.format_dialogue(result.df, "RU")

        self.assertIn("Katheryne: </span>Hello", english_output)
        self.assertIn(
            "<strong>Katheryne: </strong></span><br>Hello</p>",
            russian_output,
        )
        self.assertNotIn("<p>Hello</p>", russian_output)

    def test_markup_preset_follows_the_target_language(self) -> None:
        self.assertEqual(quest_format.markup_preset_for("RU"), "RU")
        self.assertEqual(quest_format.markup_preset_for("JP"), "RU")
        self.assertEqual(quest_format.markup_preset_for("CHS"), "CHS")
        self.assertEqual(quest_format.markup_preset_for("KR"), "KR")
        self.assertEqual(quest_format.markup_preset_for("ID"), "ID")
        self.assertEqual(quest_format.markup_preset_for("EN"), "EN")
        self.assertEqual(quest_format.markup_preset_for("DE"), "EN")

    def test_indonesian_description_and_objective_use_yellow_labels_and_white_text(
        self,
    ) -> None:
        result = quest_format.classify_dialogue(
            pd.DataFrame(
                {
                    "header": [
                        "Quest Description",
                        "Quest Objective",
                        "Paimon",
                    ],
                    "text": ["Desc text", "Objective text", "Hello"],
                }
            ),
            field_label_map = {
                "Quest Description": "Deskripsi Quest",
                "Quest Objective": "Tujuan Quest",
            },
            target_language = "ID",
            prompt_variables = False,
            prompt_headers = True,
        )

        quest_format.apply_translations(result.df, {}, result.defaults)

        output = quest_format.format_dialogue(
            result.df,
            "ID",
            target_language = "ID",
        )

        self.assertIn(
            '<span style="color: rgba(255, 214, 128, 1);">'
            "<strong>Deskripsi Quest: </strong></span>"
            '<span style="color: rgb(255, 255, 255);">Desc text</span>',
            output,
        )
        self.assertIn(
            '<span style="color: rgba(255, 214, 128, 1);">'
            "<strong>Tujuan Quest: </strong></span>"
            '<span style="color: rgb(255, 255, 255);">Objective text</span>',
            output,
        )

    def test_indonesian_location_is_yellow_with_divider_only_before_changes(
        self,
    ) -> None:
        result = quest_format.classify_dialogue(
            pd.DataFrame(
                {
                    "header": [
                        "Somewhere, Snezhnaya",
                        "Paimon",
                        "Elsewhere, Snezhnaya",
                    ],
                    "text": ["", "Hello", ""],
                }
            ),
            location_keys = {
                "Somewhere, Snezhnaya",
                "Elsewhere, Snezhnaya",
            },
            target_language = "ID",
            prompt_variables = False,
            prompt_headers = False,
        )

        output = quest_format.format_dialogue(
            result.df,
            "ID",
            target_language = "ID",
        )

        first_location = (
            '<p><span style="color: rgba(255, 214, 128, 1);">'
            "<strong>Somewhere, Snezhnaya</strong></span></p>"
        )
        second_location = (
            '<p><span style="color: rgba(255, 214, 128, 1);">'
            "<strong>Elsewhere, Snezhnaya</strong></span></p>"
        )

        first_position = output.find(first_location)

        self.assertGreaterEqual(first_position, 0)
        self.assertLess(first_position, output.find("<hr>"))
        self.assertIn(second_location, output)
        self.assertEqual(output.count("<hr>"), 1)
        self.assertIn("<hr><p></p>\n                        " + second_location, output)

    def test_indonesian_dialogue_speakers_are_white_bold(self) -> None:
        result = quest_format.classify_dialogue(
            pd.DataFrame(
                {
                    "header": ["Paimon", "Traveler", "Pengembara"],
                    "text": ["Regular line", "Traveler line", "Localized line"],
                }
            ),
            target_language = "ID",
            prompt_variables = False,
            prompt_headers = False,
        )

        output = quest_format.format_dialogue(
            result.df,
            "ID",
            target_language = "ID",
            traveler_name = "Pengembara",
        )

        self.assertIn(
            '<p><span style="color: rgb(255, 255, 255);">'
            "<strong>Paimon: </strong></span>Regular line</p>",
            output,
        )
        self.assertIn(
            '<p><span style="color: rgb(255, 255, 255);">'
            "<strong>Traveler: </strong></span>"
            '<span style="color: rgb(255, 255, 255);">Traveler line</span></p>',
            output,
        )
        self.assertIn(
            '<p><span style="color: rgb(255, 255, 255);">'
            "<strong>Pengembara: </strong></span>"
            '<span style="color: rgb(255, 255, 255);">Localized line</span></p>',
            output,
        )

    def test_indonesian_speakerless_narration_is_bold_white_inside_a_table(
        self,
    ) -> None:
        result = quest_format.classify_dialogue(
            pd.DataFrame(
                {
                    "header": ["", "Paimon"],
                    "text": ["Menu narration", "Hello"],
                }
            ),
            target_language = "ID",
            prompt_variables = False,
            prompt_headers = False,
        )

        output = quest_format.format_dialogue(
            result.df,
            "ID",
            target_language = "ID",
        )

        narration = (
            '<p><span style="color: rgb(255, 255, 255);">'
            "<strong>Menu narration</strong></span></p>"
        )
        position = output.find(narration)

        self.assertGreater(position, output.find("<table>"))
        self.assertLess(position, output.find("</table>"))

    def test_indonesian_annotations_are_white_italic_and_obtain_is_yellow_italic(
        self,
    ) -> None:
        result = quest_format.classify_dialogue(
            pd.DataFrame(
                {
                    "header": [
                        "(Flashback starts)",
                        '(Obtain "Blue Key")',
                        '(Submit "Blue Key")',
                        "(If condition)",
                    ],
                    "text": ["", "", "", ""],
                }
            ),
            field_label_map = {"Obtain": "Dapatkan"},
            material_map = {"Blue Key": "Kunci Biru"},
            target_language = "ID",
            prompt_variables = False,
            prompt_headers = True,
        )

        quest_format.apply_translations(result.df, {}, result.defaults)

        output = quest_format.format_dialogue(
            result.df,
            "ID",
            target_language = "ID",
        )

        self.assertIn(
            '<p><em><span style="color: rgb(255, 255, 255);">'
            "(Flashback starts)</span></em></p>",
            output,
        )
        self.assertIn(
            '<p><em><span style="color: rgba(255, 214, 128, 1);">'
            '(Dapatkan "Kunci Biru")</span></em></p>',
            output,
        )
        self.assertIn(
            '<p><em><span style="color: rgb(255, 255, 255);">'
            '(Submit "Blue Key")</span></em></p>',
            output,
        )
        self.assertIn(
            '<p><em><span style="color: rgb(255, 255, 255);">'
            "(If condition)</span></em></p>",
            output,
        )

    def test_indonesian_optional_label_is_white_bold_italic_inside_table(
        self,
    ) -> None:
        result = quest_format.classify_dialogue(
            pd.DataFrame(
                {
                    "header": [
                        "Optional Dialogue: Talk to X",
                        "Paimon",
                        '(Obtain "Blue Key")',
                    ],
                    "text": ["", "Hello", ""],
                }
            ),
            target_language = "ID",
            prompt_variables = False,
            prompt_headers = False,
        )

        output = quest_format.format_dialogue(
            result.df,
            "ID",
            target_language = "ID",
        )

        label = (
            '<p><span style="color: rgb(255, 255, 255);">'
            "<strong><em>Optional Dialogue: Talk to X</em></strong></span></p>"
        )
        position = output.find(label)

        self.assertGreater(position, output.find("<table>"))
        self.assertLess(position, output.find("</table>"))
        self.assertIn(
            '<p><em><span style="color: rgba(255, 214, 128, 1);">'
            '(Obtain "Blue Key")</span></em></p>',
            output,
        )

    def test_indonesian_choices_share_an_outer_table_with_nested_choices(
        self,
    ) -> None:
        result = quest_format.classify_dialogue(
            pd.DataFrame(
                {
                    "header": [
                        "Choice",
                        "1. Traveler",
                        "Tadhla",
                        "1.1. Traveler",
                        "1.2. Traveler",
                        "Paimon",
                        "2. Traveler",
                        "Tadhla",
                    ],
                    "text": [
                        "",
                        "Choice one",
                        "Reply one",
                        "Sub one",
                        "Sub two",
                        "Shared reply",
                        "Choice two",
                        "Reply two",
                    ],
                }
            ),
            target_language = "ID",
            prompt_variables = False,
            prompt_headers = False,
        )

        output = quest_format.format_dialogue(
            result.df,
            "ID",
            target_language = "ID",
        )

        self.assertEqual(output.count("<table>"), 2)
        self.assertEqual(output.count("</table>"), 2)
        self.assertEqual(output.count("<tr>"), 4)

        def table_depth(needle: str) -> int:
            position = output.find(needle)
            self.assertGreaterEqual(position, 0)

            return (
                output.count("<table>", 0, position)
                - output.count("</table>", 0, position)
            )

        self.assertEqual(table_depth("Choice one"), 1)
        self.assertEqual(table_depth("Reply one"), 1)
        self.assertEqual(table_depth("Sub one"), 2)
        self.assertEqual(table_depth("Sub two"), 2)
        self.assertEqual(table_depth("Shared reply"), 1)
        self.assertEqual(table_depth("Choice two"), 1)
        self.assertEqual(table_depth("Reply two"), 1)
        self.assertIn(
            '<p><span style="color: rgb(255, 255, 255);">'
            "<strong>Traveler: </strong></span>"
            '<span style="color: rgb(255, 255, 255);">Choice one</span></p>',
            output,
        )
        self.assertIn(
            '<p><span style="color: rgb(255, 255, 255);">'
            "<strong>Tadhla: </strong></span>Reply one</p>",
            output,
        )

    def test_indonesian_single_level_choices_share_one_table(self) -> None:
        result = quest_format.classify_dialogue(
            pd.DataFrame(
                {
                    "header": [
                        "Choice",
                        "1. Traveler",
                        "Tadhla",
                        "2. Traveler",
                        "Tadhla",
                    ],
                    "text": [
                        "",
                        "One",
                        "Reply one",
                        "Two",
                        "Reply two",
                    ],
                }
            ),
            target_language = "ID",
            prompt_variables = False,
            prompt_headers = False,
        )

        output = quest_format.format_dialogue(
            result.df,
            "ID",
            target_language = "ID",
        )

        self.assertEqual(output.count("<table>"), 1)
        self.assertEqual(output.count("<tr>"), 2)
        self.assertIn("One", output)
        self.assertIn("Two", output)

    def test_indonesian_objective_output_uses_yellow_label_and_white_text(
        self,
    ) -> None:
        output = quest_format.format_objective(
            pd.DataFrame(
                {
                    "header": ["Quest Description", "1", "2"],
                    "text": ["Desc", "First objective", "Second objective"],
                }
            ),
            target_language = "ID",
        )

        self.assertIn(
            '<span style="color: rgba(255, 214, 128, 1);">'
            "<strong>Quest Description: </strong></span>"
            '<span style="color: rgb(255, 255, 255);">Desc</span>',
            output,
        )
        self.assertIn(
            '<li><p><span style="color: rgb(255, 255, 255);">'
            "First objective</span></p></li>",
            output,
        )
        self.assertIn(
            '<li><p><span style="color: rgb(255, 255, 255);">'
            "Second objective</span></p></li>",
            output,
        )

    def test_chinese_dialogue_uses_fullwidth_colon_and_bold_speaker(self) -> None:
        result = quest_format.classify_dialogue(
            pd.DataFrame({"header": ["Paimon"], "text": ["你好"]}),
            prompt_variables = False,
            prompt_headers = False,
        )

        output = quest_format.format_dialogue(result.df, "CHS")

        self.assertIn(
            '<span style="color: rgb(255, 255, 255);">'
            "<strong>Paimon：</strong></span><br>你好</p>",
            output,
        )

    def test_chinese_objective_label_and_text_are_white(self) -> None:
        result = quest_format.classify_dialogue(
            pd.DataFrame(
                {
                    "header": ["Quest Objective", "Paimon"],
                    "text": ["找到钥匙", "你好"],
                }
            ),
            field_label_map = {"Quest Objective": "任务目标"},
            target_language = "CHS",
            prompt_variables = False,
            prompt_headers = True,
        )

        quest_format.apply_translations(result.df, {}, result.defaults)
        output = quest_format.format_dialogue(
            result.df,
            "CHS",
            target_language = "CHS",
        )

        self.assertIn(
            '<p><span style="color: rgb(255, 255, 255);">'
            "<strong>任务目标：</strong>找到钥匙</span></p>",
            output,
        )

    def test_russian_keeps_objective_before_its_description(self) -> None:
        result = quest_format.classify_dialogue(
            pd.DataFrame(
                {
                    "header": ["Quest Objective", "Quest Description"],
                    "text": ["Objective line", "Description line"],
                }
            ),
            prompt_variables = False,
            prompt_headers = False,
        )

        output = quest_format.format_dialogue(
            result.df,
            "RU",
            target_language = "RU",
        )

        self.assertLess(
            output.find("Objective line"),
            output.find("Description line"),
        )

    def test_russian_swaps_description_with_following_objective(self) -> None:
        result = quest_format.classify_dialogue(
            pd.DataFrame(
                {
                    "header": ["Quest Description", "Quest Objective"],
                    "text": ["Description line", "Objective line"],
                }
            ),
            prompt_variables = False,
            prompt_headers = False,
        )

        output = quest_format.format_dialogue(
            result.df,
            "RU",
            target_language = "RU",
        )

        self.assertLess(
            output.find("Objective line"),
            output.find("Description line"),
        )

    def test_russian_keeps_repeating_objective_description_pairs(self) -> None:
        result = quest_format.classify_dialogue(
            pd.DataFrame(
                {
                    "header": [
                        "Quest Objective",
                        "Quest Description",
                        "Quest Objective",
                        "Quest Description",
                    ],
                    "text": [
                        "Objective one",
                        "Description one",
                        "Objective two",
                        "Description two",
                    ],
                }
            ),
            prompt_variables = False,
            prompt_headers = False,
        )

        output = quest_format.format_dialogue(
            result.df,
            "RU",
            target_language = "RU",
        )

        self.assertLess(
            output.find("Objective one"),
            output.find("Description one"),
        )
        self.assertLess(
            output.find("Description one"),
            output.find("Objective two"),
        )
        self.assertLess(
            output.find("Objective two"),
            output.find("Description two"),
        )

    def test_russian_swaps_repeating_description_objective_pairs(self) -> None:
        result = quest_format.classify_dialogue(
            pd.DataFrame(
                {
                    "header": [
                        "Quest Description",
                        "Quest Objective",
                        "Quest Description",
                        "Quest Objective",
                    ],
                    "text": [
                        "Description one",
                        "Objective one",
                        "Description two",
                        "Objective two",
                    ],
                }
            ),
            prompt_variables = False,
            prompt_headers = False,
        )

        output = quest_format.format_dialogue(
            result.df,
            "RU",
            target_language = "RU",
        )

        self.assertLess(
            output.find("Objective one"),
            output.find("Description one"),
        )
        self.assertLess(
            output.find("Description one"),
            output.find("Objective two"),
        )
        self.assertLess(
            output.find("Objective two"),
            output.find("Description two"),
        )

    def test_russian_does_not_regroup_objectives_before_descriptions(self) -> None:
        result = quest_format.classify_dialogue(
            pd.DataFrame(
                {
                    "header": [
                        "Quest Objective",
                        "Quest Objective",
                        "Quest Description",
                    ],
                    "text": [
                        "First objective",
                        "Second objective",
                        "Description line",
                    ],
                }
            ),
            prompt_variables = False,
            prompt_headers = False,
        )

        output = quest_format.format_dialogue(
            result.df,
            "RU",
            target_language = "RU",
        )

        self.assertLess(
            output.find("First objective"),
            output.find("Second objective"),
        )
        self.assertLess(
            output.find("Second objective"),
            output.find("Description line"),
        )

    def test_russian_removes_blank_between_location_and_description(self) -> None:
        result = quest_format.classify_dialogue(
            pd.DataFrame(
                {
                    "header": [
                        "Somewhere, Snezhnaya",
                        "",
                        "Quest Description",
                        "Paimon",
                    ],
                    "text": ["", "", "Description line", "Hello"],
                }
            ),
            location_keys = {"Somewhere, Snezhnaya"},
            target_language = "RU",
            prompt_variables = False,
            prompt_headers = False,
        )

        output = quest_format.format_dialogue(
            result.df,
            "RU",
            target_language = "RU",
        )

        segment = output[
            output.find("Somewhere, Snezhnaya"):
            output.find("Description line")
        ]
        self.assertNotIn("<p></p>", segment)

    def test_russian_keeps_one_blank_between_consecutive_objectives(self) -> None:
        result = quest_format.classify_dialogue(
            pd.DataFrame(
                {
                    "header": [
                        "Quest Objective",
                        "",
                        "Quest Objective",
                        "Paimon",
                    ],
                    "text": [
                        "First objective",
                        "",
                        "Second objective",
                        "Hello",
                    ],
                }
            ),
            prompt_variables = False,
            prompt_headers = False,
        )

        output = quest_format.format_dialogue(
            result.df,
            "RU",
            target_language = "RU",
        )

        segment = output[
            output.find("First objective"):
            output.find("Second objective")
        ]
        self.assertEqual(segment.count("<p></p>"), 1)

    def test_russian_parenthetical_annotations_get_one_blank_after_them(
        self,
    ) -> None:
        result = quest_format.classify_dialogue(
            pd.DataFrame(
                {
                    "header": [
                        "Paimon",
                        "(Catch up to the thief)",
                        "???",
                        "(Interact with the thief)",
                        "",
                        "???",
                    ],
                    "text": ["Before", "", "Seriously?!", "", "", "Hehe"],
                }
            ),
            target_language = "RU",
            prompt_variables = False,
            prompt_headers = False,
        )

        output = quest_format.format_dialogue(
            result.df,
            "RU",
            target_language = "RU",
        )

        for annotation, reply in (
            ("(Catch up to the thief)", "Seriously?!"),
            ("(Interact with the thief)", "Hehe"),
        ):
            segment = output[
                output.find(annotation):
                output.find(reply)
            ]
            self.assertEqual(segment.count("<p></p>"), 1)

    def test_russian_conditions_lose_italics_but_annotations_keep_them(
        self,
    ) -> None:
        headers = [
            "(If condition)",
            "(When something)",
            "(While something)",
            '(Obtain "Blue Key")',
            '(Submit "Blue Key")',
            "(Catch up to the thief)",
            "Paimon",
        ]
        result = quest_format.classify_dialogue(
            pd.DataFrame(
                {
                    "header": headers,
                    "text": ["", "", "", "", "", "", "Hello"],
                }
            ),
            target_language = "RU",
            prompt_variables = False,
            prompt_headers = False,
        )

        output = quest_format.format_dialogue(
            result.df,
            "RU",
            target_language = "RU",
        )

        for header in headers[:5]:
            self.assertIn("<p>%s</p>" % header, output)
            self.assertNotIn("<em>%s</em>" % header, output)

        self.assertIn("<p><em>(Catch up to the thief)</em></p>", output)

    def test_russian_quest_objective_gets_a_blank_before_and_after(self) -> None:
        result = quest_format.classify_dialogue(
            pd.DataFrame(
                {
                    "header": [
                        "Paimon",
                        "Quest Objective",
                        "Paimon",
                    ],
                    "text": ["Before", "Find the thing", "After"],
                }
            ),
            target_language = "RU",
            prompt_variables = False,
            prompt_headers = False,
        )

        output = quest_format.format_dialogue(
            result.df,
            "RU",
            target_language = "RU",
        )

        before = output[output.find("Before"):output.find("Find the thing")]
        after = output[output.find("Find the thing"):output.find("After")]

        self.assertIn("<p></p>", before)
        self.assertIn("<p></p>", after)

    def test_russian_objective_before_description_has_no_blank_after_it(
        self,
    ) -> None:
        result = quest_format.classify_dialogue(
            pd.DataFrame(
                {
                    "header": [
                        "Paimon",
                        "Quest Description",
                        "Quest Objective",
                        "Paimon",
                    ],
                    "text": ["Before", "Describe it", "Find the thing", "After"],
                }
            ),
            target_language = "RU",
            prompt_variables = False,
            prompt_headers = False,
        )

        output = quest_format.format_dialogue(
            result.df,
            "RU",
            target_language = "RU",
        )

        before = output[output.find("Before"):output.find("Find the thing")]
        between = output[
            output.find("Find the thing"):
            output.find("Describe it")
        ]

        self.assertIn("<p></p>", before)
        self.assertNotIn("<p></p>", between)

    def test_russian_mid_dialogue_choice_has_no_blanks_around_it(self) -> None:
        result = quest_format.classify_dialogue(
            pd.DataFrame(
                {
                    "header": [
                        "Khedive",
                        "",
                        "Choice",
                        "1. Traveler",
                        "2. Traveler",
                        "",
                        "Khedive",
                    ],
                    "text": [
                        "Unfortunately, I",
                        "",
                        "",
                        "A research lab",
                        "Aren't you a",
                        "",
                        "We Amurta take",
                    ],
                }
            ),
            target_language = "RU",
            prompt_variables = False,
            prompt_headers = False,
        )

        output = quest_format.format_dialogue(
            result.df,
            "RU",
            target_language = "RU",
        )

        before = output[
            output.find("Unfortunately, I"):
            output.find("A research lab")
        ]
        after = output[
            output.find("Aren't you a"):
            output.find("We Amurta take")
        ]

        self.assertNotIn("<p></p>", before)
        self.assertNotIn("<p></p>", after)

    def test_russian_choice_inside_an_optional_table_keeps_its_gap(self) -> None:
        result = quest_format.classify_dialogue(
            pd.DataFrame(
                {
                    "header": [
                        "Optional Dialogue: Talk to X",
                        "Choice",
                        "1. Traveler",
                        "2. Traveler",
                    ],
                    "text": ["", "", "One", "Two"],
                }
            ),
            target_language = "RU",
            prompt_variables = False,
            prompt_headers = False,
        )

        output = quest_format.format_dialogue(
            result.df,
            "RU",
            target_language = "RU",
        )

        between = output[output.find("One"):output.find("Two")]

        self.assertIn("<p></p>", between)

    def test_location_is_moved_above_a_leading_description(self) -> None:
        result = quest_format.classify_dialogue(
            pd.DataFrame(
                {
                    "header": [
                        "Quest Description",
                        "Somewhere, Snezhnaya",
                        "Quest Objective",
                        "Paimon",
                    ],
                    "text": ["Description line", "", "Objective line", "Hello"],
                }
            ),
            location_keys = {"Somewhere, Snezhnaya"},
            prompt_variables = False,
            prompt_headers = False,
        )

        for language in ("EN", "RU", "JP", "CHS", "KR"):
            with self.subTest(language = language):
                output = quest_format.format_dialogue(
                    result.df,
                    quest_format.markup_preset_for(language),
                    target_language = language,
                )

                self.assertLess(
                    output.find("Somewhere, Snezhnaya"),
                    output.find("Description line"),
                )

    def test_location_is_not_moved_from_the_middle_of_dialogue(self) -> None:
        result = quest_format.classify_dialogue(
            pd.DataFrame(
                {
                    "header": ["Paimon", "Somewhere, Snezhnaya", "Paimon"],
                    "text": ["Before", "", "After"],
                }
            ),
            location_keys = {"Somewhere, Snezhnaya"},
            prompt_variables = False,
            prompt_headers = False,
        )

        output = quest_format.format_dialogue(
            result.df,
            "EN",
            target_language = "EN",
        )

        self.assertLess(output.find("Before"), output.find("Somewhere"))
        self.assertLess(output.find("Somewhere"), output.find("After"))

    def test_mid_dialogue_location_gets_a_horizontal_rule(self) -> None:
        result = quest_format.classify_dialogue(
            pd.DataFrame(
                {
                    "header": [
                        "Somewhere, Snezhnaya",
                        "Paimon",
                        "Elsewhere, Snezhnaya",
                        "Paimon",
                    ],
                    "text": ["", "Before", "", "After"],
                }
            ),
            location_keys = {
                "Somewhere, Snezhnaya",
                "Elsewhere, Snezhnaya",
            },
            prompt_variables = False,
            prompt_headers = False,
        )

        output = quest_format.format_dialogue(
            result.df,
            "EN",
            target_language = "EN",
        )

        self.assertEqual(output.count("<hr>"), 1)
        self.assertIn("<hr><p></p>", output)
        self.assertLess(output.find("Somewhere"), output.find("<hr>"))
        self.assertLess(output.find("<hr>"), output.find("Elsewhere"))
        self.assertLess(output.find("Before"), output.find("<hr>"))

    def test_location_change_before_dialogue_gets_a_horizontal_rule(self) -> None:
        result = quest_format.classify_dialogue(
            pd.DataFrame(
                {
                    "header": [
                        "Somewhere, Snezhnaya",
                        "Quest Objective",
                        "Elsewhere, Snezhnaya",
                        "Paimon",
                    ],
                    "text": ["", "Go somewhere", "", "Hello"],
                }
            ),
            location_keys = {
                "Somewhere, Snezhnaya",
                "Elsewhere, Snezhnaya",
            },
            prompt_variables = False,
            prompt_headers = False,
        )

        output = quest_format.format_dialogue(
            result.df,
            "EN",
            target_language = "EN",
        )

        self.assertEqual(output.count("<hr>"), 1)
        self.assertIn("<hr><p></p>", output)
        self.assertLess(output.find("Somewhere"), output.find("<hr>"))
        self.assertLess(output.find("<hr>"), output.find("Elsewhere"))
        self.assertLess(output.find("Go somewhere"), output.find("<hr>"))

    def test_opening_location_does_not_get_a_horizontal_rule(self) -> None:
        result = quest_format.classify_dialogue(
            pd.DataFrame(
                {
                    "header": ["Somewhere, Snezhnaya", "Paimon"],
                    "text": ["", "Hello"],
                }
            ),
            location_keys = {"Somewhere, Snezhnaya"},
            prompt_variables = False,
            prompt_headers = False,
        )

        output = quest_format.format_dialogue(
            result.df,
            "EN",
            target_language = "EN",
        )

        self.assertNotIn("<hr>", output)

    def test_japanese_location_uses_the_location_color(self) -> None:
        result = quest_format.classify_dialogue(
            pd.DataFrame(
                {
                    "header": ["Somewhere, Snezhnaya"],
                    "text": [""],
                }
            ),
            location_keys = {"Somewhere, Snezhnaya"},
            prompt_variables = False,
            prompt_headers = False,
        )

        output = quest_format.format_dialogue(
            result.df,
            "JP",
            target_language = "JP",
        )

        self.assertIn(
            'color: rgba(235, 228, 216, 1);',
            output,
        )
        self.assertNotIn("<strong>", output)

    def test_japanese_location_ruby_is_converted(self) -> None:
        header = (
            "ナド・クライ "
            "浴{RUBY#[D]よっこう}光の台{RUBY#[D]だいち}地"
        )
        result = quest_format.classify_dialogue(
            pd.DataFrame({"header": [header], "text": [""]}),
            location_keys = {header},
            target_language = "JP",
            prompt_variables = False,
            prompt_headers = False,
        )

        output = quest_format.format_dialogue(
            result.df,
            "JP",
            target_language = "JP",
        )

        self.assertIn(
            '<custom-ruby data-ruby="浴光|よっこう"></custom-ruby>',
            output,
        )
        self.assertIn(
            '<custom-ruby data-ruby="台地|だいち"></custom-ruby>',
            output,
        )
        self.assertNotIn("{RUBY#", output)

    def test_russian_choice_separates_a_different_speaker_response(self) -> None:
        result = quest_format.classify_dialogue(
            pd.DataFrame(
                {
                    "header": ["Choice", "1. Traveler", "Paimon"],
                    "text": ["", "Pick this", "Response line"],
                }
            ),
            prompt_variables = False,
            prompt_headers = False,
        )

        output = quest_format.format_dialogue(
            result.df,
            "RU",
            target_language = "RU",
        )

        segment = output[
            output.find("Pick this"):output.find("Response line")
        ]
        self.assertIn("<p></p>", segment)

    def test_russian_choice_keeps_same_speaker_response_tight(self) -> None:
        result = quest_format.classify_dialogue(
            pd.DataFrame(
                {
                    "header": ["Choice", "1. Traveler", "Traveler"],
                    "text": ["", "Pick this", "Response line"],
                }
            ),
            prompt_variables = False,
            prompt_headers = False,
        )

        output = quest_format.format_dialogue(
            result.df,
            "RU",
            target_language = "RU",
        )

        segment = output[
            output.find("Pick this"):output.find("Response line")
        ]
        self.assertNotIn("<p></p>", segment)

    def test_english_choice_keeps_a_different_speaker_response_tight(self) -> None:
        result = quest_format.classify_dialogue(
            pd.DataFrame(
                {
                    "header": ["Choice", "1. Traveler", "Paimon"],
                    "text": ["", "Pick this", "Response line"],
                }
            ),
            prompt_variables = False,
            prompt_headers = False,
        )

        output = quest_format.format_dialogue(
            result.df,
            "EN",
            target_language = "EN",
        )

        segment = output[
            output.find("Pick this"):output.find("Response line")
        ]
        self.assertNotIn("<p></p>", segment)

    def test_condition_header_with_comma_is_not_a_location(self) -> None:
        header = (
            'If "On One Side a Palace, On the Other a Tomb" '
            "quest is not completed"
        )

        self.assertEqual(quest_format.classify_row(header, ""), "sub_mission")

        result = quest_format.classify_dialogue(
            pd.DataFrame(
                {
                    "header": [header, "Paimon"],
                    "text": ["", "Line"],
                    "conditional": ["1", "1"],
                }
            ),
            prompt_variables = False,
            prompt_headers = False,
        )

        output = quest_format.format_dialogue(
            result.df,
            "RU",
            target_language = "RU",
        )

        self.assertIn("<p>%s</p>" % header, output)
        self.assertNotIn("<em>%s</em>" % header, output)
        self.assertNotIn("<strong>%s</strong>" % header, output)

    def test_conditional_dialogue_separates_different_speakers(self) -> None:
        result = quest_format.classify_dialogue(
            pd.DataFrame(
                {
                    "header": [
                        "If the quest is active",
                        "Paimon",
                        "Traveler",
                        "Paimon",
                    ],
                    "text": ["", "One", "Two", "Three"],
                    "conditional": ["1", "1", "1", "1"],
                }
            ),
            prompt_variables = False,
            prompt_headers = False,
        )

        output = quest_format.format_dialogue(
            result.df,
            "RU",
            target_language = "RU",
        )

        self.assertIn("<p></p>", output[output.find("One"):output.find("Two")])
        self.assertIn(
            "<p></p>",
            output[output.find("Two"):output.find("Three")],
        )

    def test_nested_choice_tables_get_a_gap_inside_a_conditional_block(
        self,
    ) -> None:
        result = quest_format.classify_dialogue(
            pd.DataFrame(
                {
                    "header": [
                        "If the quest is active",
                        "Choice",
                        "1. Traveler",
                        "2. Traveler",
                    ],
                    "text": ["", "", "Pick one", "Pick two"],
                    "conditional": ["1", "1", "1", "1"],
                }
            ),
            prompt_variables = False,
            prompt_headers = False,
        )

        output = quest_format.format_dialogue(
            result.df,
            "RU",
            target_language = "RU",
        )

        between = output[output.find("Pick one"):output.find("Pick two")]
        self.assertIn("<p></p>", between)

    def test_russian_nested_choices_nest_inside_outer_choice_table(self) -> None:
        result = quest_format.classify_dialogue(
            pd.DataFrame(
                {
                    "header": [
                        "Choice",
                        "1. Traveler",
                        "Tadhla",
                        "Choice",
                        "1.1. Traveler",
                        "Tadhla",
                        "1.2. Traveler",
                        "Tadhla",
                        "2. Traveler",
                        "Tadhla",
                    ],
                    "text": [
                        "",
                        "Outer one",
                        "Outer reply",
                        "",
                        "Nested one",
                        "Nested reply one",
                        "Nested two",
                        "Nested reply two",
                        "Outer two",
                        "Outer reply two",
                    ],
                }
            ),
            prompt_variables = False,
            prompt_headers = False,
        )

        output = quest_format.format_dialogue(
            result.df,
            "RU",
            target_language = "RU",
        )

        self.assertEqual(output.count("<table>"), output.count("</table>"))

        def table_depth(needle: str) -> int:
            position = output.find(needle)
            self.assertGreaterEqual(position, 0)

            return (
                output.count("<table>", 0, position)
                - output.count("</table>", 0, position)
            )

        self.assertEqual(table_depth("Outer one"), 1)
        self.assertEqual(table_depth("Nested one"), 2)
        self.assertEqual(table_depth("Nested two"), 2)
        self.assertEqual(table_depth("Outer two"), 1)

    def _assert_nested_choice_group_returns_to_outer_branch(
        self,
        headers: list[str],
        texts: list[str],
    ) -> None:
        result = quest_format.classify_dialogue(
            pd.DataFrame({"header": headers, "text": texts}),
            prompt_variables = False,
            prompt_headers = False,
        )

        output = quest_format.format_dialogue(
            result.df,
            "RU",
            target_language = "RU",
        )

        self.assertEqual(output.count("<table>"), output.count("</table>"))

        def table_depth(needle: str) -> int:
            position = output.find(needle)
            self.assertGreaterEqual(position, 0)

            return (
                output.count("<table>", 0, position)
                - output.count("</table>", 0, position)
            )

        self.assertEqual(table_depth("Outer one"), 1)
        self.assertEqual(table_depth("Variant one"), 2)
        self.assertEqual(table_depth("Variant two"), 2)
        self.assertEqual(table_depth("Shared reply"), 1)
        self.assertEqual(table_depth("Outer two"), 1)

    def test_nested_choice_group_is_closed_before_outer_branch_content(
        self,
    ) -> None:
        self._assert_nested_choice_group_returns_to_outer_branch(
            [
                "Choice",
                "1. Traveler",
                "Paimon",
                "1.1. Traveler",
                "1.2. Traveler",
                "Paimon",
                "2. Traveler",
            ],
            [
                "",
                "Outer one",
                "Outer reply",
                "Variant one",
                "Variant two",
                "Shared reply",
                "Outer two",
            ],
        )

    def test_nested_choice_group_before_a_blank_returns_to_outer_branch(
        self,
    ) -> None:
        self._assert_nested_choice_group_returns_to_outer_branch(
            [
                "Choice",
                "1. Traveler",
                "Paimon",
                "1.1. Traveler",
                "1.2. Traveler",
                "",
                "Paimon",
                "2. Traveler",
            ],
            [
                "",
                "Outer one",
                "Outer reply",
                "Variant one",
                "Variant two",
                "",
                "Shared reply",
                "Outer two",
            ],
        )

    def test_nested_choice_replies_stay_inside_their_branch(self) -> None:
        result = quest_format.classify_dialogue(
            pd.DataFrame(
                {
                    "header": [
                        "Choice",
                        "1. Traveler",
                        "Paimon",
                        "Choice",
                        "1.1. Traveler",
                        "Paimon",
                        "1.2. Traveler",
                        "Paimon",
                        "2. Traveler",
                        "Paimon",
                    ],
                    "text": [
                        "",
                        "Outer one",
                        "Outer reply",
                        "",
                        "Nested one",
                        "Nested reply one",
                        "Nested two",
                        "Nested reply two",
                        "Outer two",
                        "Outer reply two",
                    ],
                }
            ),
            prompt_variables = False,
            prompt_headers = False,
        )

        output = quest_format.format_dialogue(
            result.df,
            "RU",
            target_language = "RU",
        )

        self.assertEqual(output.count("<table>"), output.count("</table>"))

        def table_depth(needle: str) -> int:
            position = output.find(needle)
            self.assertGreaterEqual(position, 0)

            return (
                output.count("<table>", 0, position)
                - output.count("</table>", 0, position)
            )

        self.assertEqual(table_depth("Nested one"), 2)
        self.assertEqual(table_depth("Nested reply one"), 2)
        self.assertEqual(table_depth("Nested two"), 2)
        self.assertEqual(table_depth("Nested reply two"), 2)
        self.assertEqual(table_depth("Outer two"), 1)

    def test_russian_nested_choices_inside_a_conditional_block(self) -> None:
        result = quest_format.classify_dialogue(
            pd.DataFrame(
                {
                    "header": [
                        "If condition",
                        "Paimon",
                        "Choice",
                        "1. Traveler",
                        "Paimon",
                        "Choice",
                        "1.1. Traveler",
                        "Paimon",
                        "2. Traveler",
                        "Paimon",
                        "",
                    ],
                    "text": [
                        "",
                        "Inside line",
                        "",
                        "Outer one",
                        "Outer reply",
                        "",
                        "Nested one",
                        "Nested reply",
                        "Outer two",
                        "Outer reply two",
                        "",
                    ],
                    "conditional": ["1"] * 10 + [""],
                }
            ),
            prompt_variables = False,
            prompt_headers = False,
        )

        output = quest_format.format_dialogue(
            result.df,
            "RU",
            target_language = "RU",
        )

        self.assertEqual(output.count("<table>"), output.count("</table>"))

        def table_depth(needle: str) -> int:
            position = output.find(needle)
            self.assertGreaterEqual(position, 0)

            return (
                output.count("<table>", 0, position)
                - output.count("</table>", 0, position)
            )

        self.assertEqual(table_depth("Inside line"), 1)
        self.assertEqual(table_depth("Outer one"), 2)
        self.assertEqual(table_depth("Nested one"), 3)
        self.assertEqual(table_depth("Outer two"), 2)

    def test_russian_choice_inside_an_optional_block_keeps_tables_balanced(
        self,
    ) -> None:
        result = quest_format.classify_dialogue(
            pd.DataFrame(
                {
                    "header": [
                        "Optional Dialogue: Talk to X",
                        "Paimon",
                        "Choice",
                        "1. Traveler",
                        "Paimon",
                        "",
                        "Paimon",
                    ],
                    "text": [
                        "",
                        "Inside line",
                        "",
                        "Pick one",
                        "Reply",
                        "",
                        "After line",
                    ],
                    "optional": ["", "1", "1", "1", "1", "", ""],
                }
            ),
            prompt_variables = False,
            prompt_headers = False,
        )

        output = quest_format.format_dialogue(
            result.df,
            "RU",
            target_language = "RU",
        )

        self.assertEqual(output.count("<table>"), 2)
        self.assertEqual(output.count("</table>"), 2)
        self.assertLess(
            output.find("Inside line"),
            output.find("Pick one"),
        )
        self.assertLess(
            output.find("Pick one"),
            output.rfind("</table>"),
        )
        self.assertLess(
            output.rfind("</table>"),
            output.find("After line"),
        )

    def test_english_nested_choices_nest_inside_outer_choice_table(self) -> None:
        result = quest_format.classify_dialogue(
            pd.DataFrame(
                {
                    "header": [
                        "Choice",
                        "1. Traveler",
                        "Tadhla",
                        "Choice",
                        "1.1. Traveler",
                        "Tadhla",
                        "1.2. Traveler",
                        "Tadhla",
                        "2. Traveler",
                        "Tadhla",
                    ],
                    "text": [
                        "",
                        "Outer one",
                        "Outer reply",
                        "",
                        "Nested one",
                        "Nested reply one",
                        "Nested two",
                        "Nested reply two",
                        "Outer two",
                        "Outer reply two",
                    ],
                }
            ),
            prompt_variables = False,
            prompt_headers = False,
        )

        output = quest_format.format_dialogue(
            result.df,
            "EN",
            target_language = "EN",
        )

        self.assertEqual(output.count("<table>"), output.count("</table>"))

        def table_depth(needle: str) -> int:
            position = output.find(needle)
            self.assertGreaterEqual(position, 0)

            return (
                output.count("<table>", 0, position)
                - output.count("</table>", 0, position)
            )

        self.assertEqual(table_depth("Outer one"), 1)
        self.assertEqual(table_depth("Nested one"), 2)
        self.assertEqual(table_depth("Nested two"), 2)
        self.assertEqual(table_depth("Outer two"), 1)

    def test_english_nested_choices_inside_a_conditional_block(self) -> None:
        result = quest_format.classify_dialogue(
            pd.DataFrame(
                {
                    "header": [
                        "If condition",
                        "Paimon",
                        "Choice",
                        "1. Traveler",
                        "Paimon",
                        "Choice",
                        "1.1. Traveler",
                        "Paimon",
                        "2. Traveler",
                        "Paimon",
                        "",
                    ],
                    "text": [
                        "",
                        "Inside line",
                        "",
                        "Outer one",
                        "Outer reply",
                        "",
                        "Nested one",
                        "Nested reply",
                        "Outer two",
                        "Outer reply two",
                        "",
                    ],
                    "conditional": ["1"] * 10 + [""],
                }
            ),
            prompt_variables = False,
            prompt_headers = False,
        )

        output = quest_format.format_dialogue(
            result.df,
            "EN",
            target_language = "EN",
        )

        self.assertEqual(output.count("<table>"), output.count("</table>"))

        def table_depth(needle: str) -> int:
            position = output.find(needle)
            self.assertGreaterEqual(position, 0)

            return (
                output.count("<table>", 0, position)
                - output.count("</table>", 0, position)
            )

        self.assertEqual(table_depth("Inside line"), 1)
        self.assertEqual(table_depth("Outer one"), 2)
        self.assertEqual(table_depth("Nested one"), 3)
        self.assertEqual(table_depth("Outer two"), 2)

    def test_english_non_nested_choices_keep_separate_boxes(self) -> None:
        result = quest_format.classify_dialogue(
            pd.DataFrame(
                {
                    "header": ["Choice", "1. Traveler", "2. Traveler"],
                    "text": ["", "Pick one", "Pick two"],
                }
            ),
            prompt_variables = False,
            prompt_headers = False,
        )

        output = quest_format.format_dialogue(
            result.df,
            "EN",
            target_language = "EN",
        )

        self.assertEqual(output.count("<table>"), 2)
        self.assertEqual(output.count("</table>"), 2)

    def test_chinese_nested_choices_keep_fullwidth_colons(self) -> None:
        result = quest_format.classify_dialogue(
            pd.DataFrame(
                {
                    "header": [
                        "Choice",
                        "1. Traveler",
                        "Choice",
                        "1.1. Traveler",
                        "2. Traveler",
                    ],
                    "text": [
                        "",
                        "Outer one",
                        "",
                        "Nested one",
                        "Outer two",
                    ],
                }
            ),
            prompt_variables = False,
            prompt_headers = False,
        )

        output = quest_format.format_dialogue(
            result.df,
            "CHS",
            target_language = "CHS",
        )

        self.assertEqual(output.count("<table>"), output.count("</table>"))
        self.assertIn("Traveler：</strong>Nested one", output)

    def test_korean_nested_choices_keep_their_colors(self) -> None:
        result = quest_format.classify_dialogue(
            pd.DataFrame(
                {
                    "header": [
                        "Choice",
                        "1. Traveler",
                        "Choice",
                        "1.1. Traveler",
                        "2. Traveler",
                    ],
                    "text": [
                        "",
                        "Outer one",
                        "",
                        "Nested one",
                        "Outer two",
                    ],
                }
            ),
            prompt_variables = False,
            prompt_headers = False,
        )

        output = quest_format.format_dialogue(
            result.df,
            "KR",
            target_language = "KR",
        )

        self.assertEqual(output.count("<table>"), output.count("</table>"))
        self.assertIn("rgba(255, 214, 128, 1)", output)
        self.assertIn("Nested one", output)

    def test_top_level_choice_tables_keep_default_spacing(self) -> None:
        result = quest_format.classify_dialogue(
            pd.DataFrame(
                {
                    "header": ["Choice", "1. Traveler", "2. Traveler"],
                    "text": ["", "Pick one", "Pick two"],
                }
            ),
            prompt_variables = False,
            prompt_headers = False,
        )

        output = quest_format.format_dialogue(
            result.df,
            "RU",
            target_language = "RU",
        )

        between = output[output.find("Pick one"):output.find("Pick two")]
        self.assertNotIn("<p></p>", between)

    def test_optional_header_does_not_create_an_empty_table(self) -> None:
        result = quest_format.classify_dialogue(
            pd.DataFrame(
                {
                    "header": [
                        "Optional dialogue - before starting the quest",
                        "",
                        "1 starting location",
                        "Somewhere, Snezhnaya",
                        "Paimon",
                    ],
                    "text": ["", "", "", "", "Hello"],
                }
            ),
            location_keys = {"Somewhere, Snezhnaya"},
            target_language = "RU",
            prompt_variables = False,
            prompt_headers = False,
        )

        output = quest_format.format_dialogue(
            result.df,
            "RU",
            target_language = "RU",
        )

        self.assertIn(
            "<p>Optional dialogue - before starting the quest</p>",
            output,
        )
        self.assertNotIn("<table>", output)
        self.assertIn("<em>1 starting location</em>", output)

    def test_optional_blocks_are_rendered_as_tables(self) -> None:
        result = quest_format.classify_dialogue(
            pd.DataFrame(
                {
                    "header": [
                        "Optional dialogue - before starting the quest",
                        "",
                        "1 starting location",
                        "Somewhere, Snezhnaya",
                        "Paimon",
                        "",
                        "2 starting location",
                        "Elsewhere, Snezhnaya",
                        "Paimon",
                    ],
                    "text": ["", "", "", "", "One", "", "", "", "Two"],
                    "optional": ["", "", "", "1", "1", "1", "", "2", "2"],
                }
            ),
            location_keys = {
                "Somewhere, Snezhnaya",
                "Elsewhere, Snezhnaya",
            },
            target_language = "RU",
            prompt_variables = False,
            prompt_headers = False,
        )

        output = quest_format.format_dialogue(
            result.df,
            "RU",
            target_language = "RU",
        )

        self.assertEqual(output.count("<table>"), 2)
        self.assertEqual(output.count("</table>"), 2)

        first_table = output.find("<table>")
        second_label = output.find("2 starting location")
        second_table = output.find("<table>", second_label)

        self.assertLess(output.find("1 starting location"), first_table)
        self.assertLess(first_table, output.find("Somewhere"))
        self.assertLess(output.find("</table>"), second_label)
        self.assertLess(second_label, second_table)
        self.assertLess(second_table, output.find("Elsewhere"))

    def test_conditional_block_keeps_choice_boxes(self) -> None:
        result = quest_format.classify_dialogue(
            pd.DataFrame(
                {
                    "header": [
                        "If Traveler has an invitation",
                        "Paimon",
                        "Choice",
                        "1. Traveler",
                        "Paimon",
                        "Paimon",
                    ],
                    "text": [
                        "",
                        "Inside line",
                        "",
                        "Pick this",
                        "Response line",
                        "After line",
                    ],
                    "conditional": ["1", "1", "1", "1", "1", ""],
                }
            ),
            prompt_variables = False,
            prompt_headers = False,
        )

        output = quest_format.format_dialogue(
            result.df,
            "RU",
            target_language = "RU",
        )

        self.assertEqual(output.count("<table>"), 2)
        self.assertEqual(output.count("</table>"), 2)

        conditional_start = output.find("<table>")
        choice_start = output.find("<table>", conditional_start + 1)
        choice_end = output.find("</table>", choice_start)
        conditional_end = output.rfind("</table>")

        self.assertLess(output.find("If Traveler"), conditional_start)
        self.assertLess(conditional_start, output.find("Inside line"))
        self.assertLess(output.find("Inside line"), choice_start)
        self.assertLess(choice_start, output.find("Pick this"))
        self.assertLess(output.find("Pick this"), choice_end)
        self.assertLess(choice_end, conditional_end)
        self.assertLess(conditional_end, output.find("After line"))

    def test_russian_optional_dialogue_separates_different_speakers(self) -> None:
        result = quest_format.classify_dialogue(
            pd.DataFrame(
                {
                    "header": [
                        "Optional Dialogue: Talk to Someone",
                        "Paimon",
                        "Alyosha",
                    ],
                    "text": ["", "First line", "Second line"],
                }
            ),
            prompt_variables = False,
            prompt_headers = False,
        )

        output = quest_format.format_dialogue(
            result.df,
            "RU",
            target_language = "RU",
        )

        segment = output[
            output.find("First line"):output.find("Second line")
        ]
        self.assertIn("<p></p>", segment)

    def test_russian_optional_dialogue_keeps_same_speaker_tight(self) -> None:
        result = quest_format.classify_dialogue(
            pd.DataFrame(
                {
                    "header": [
                        "Optional Dialogue: Talk to Someone",
                        "Paimon",
                        "Paimon",
                    ],
                    "text": ["", "First line", "Second line"],
                }
            ),
            prompt_variables = False,
            prompt_headers = False,
        )

        output = quest_format.format_dialogue(
            result.df,
            "RU",
            target_language = "RU",
        )

        segment = output[
            output.find("First line"):output.find("Second line")
        ]
        self.assertNotIn("<p></p>", segment)

    def test_english_optional_dialogue_keeps_speakers_tight(self) -> None:
        result = quest_format.classify_dialogue(
            pd.DataFrame(
                {
                    "header": [
                        "Optional Dialogue: Talk to Someone",
                        "Paimon",
                        "Alyosha",
                    ],
                    "text": ["", "First line", "Second line"],
                }
            ),
            prompt_variables = False,
            prompt_headers = False,
        )

        output = quest_format.format_dialogue(
            result.df,
            "EN",
            target_language = "EN",
        )

        segment = output[
            output.find("First line"):output.find("Second line")
        ]
        self.assertNotIn("<p></p>", segment)

    def test_description_order_is_unchanged_for_english(self) -> None:
        result = quest_format.classify_dialogue(
            pd.DataFrame(
                {
                    "header": ["Quest Objective", "Quest Description"],
                    "text": ["Objective line", "Description line"],
                }
            ),
            prompt_variables = False,
            prompt_headers = False,
        )

        output = quest_format.format_dialogue(
            result.df,
            "EN",
            target_language = "EN",
        )

        self.assertLess(
            output.find("Objective line"),
            output.find("Description line"),
        )

    def test_chinese_description_label_is_bold_and_text_is_plain(self) -> None:
        result = quest_format.classify_dialogue(
            pd.DataFrame(
                {
                    "header": ["Quest Description", "Paimon"],
                    "text": ["一段描述", "你好"],
                }
            ),
            field_label_map = {"Quest Description": "任务描述"},
            target_language = "CHS",
            prompt_variables = False,
            prompt_headers = True,
        )

        quest_format.apply_translations(result.df, {}, result.defaults)
        output = quest_format.format_dialogue(
            result.df,
            "CHS",
            target_language = "CHS",
        )

        self.assertIn(
            '<p><span style="color: rgb(255, 255, 255);">'
            "<strong>任务描述：</strong></span>一段描述</p>",
            output,
        )

    def test_chinese_optional_header_uses_a_fullwidth_colon(self) -> None:
        result = quest_format.classify_dialogue(
            pd.DataFrame(
                {
                    "header": ["Optional Dialogue: Talk to Anastasya"],
                    "text": [""],
                }
            ),
            field_label_map = {"Optional Dialogue": "可选对话"},
            target_language = "CHS",
            prompt_variables = False,
            prompt_headers = True,
        )

        quest_format.apply_translations(result.df, {}, result.defaults)
        output = quest_format.format_dialogue(
            result.df,
            "CHS",
            target_language = "CHS",
        )

        self.assertIn("<p>可选对话：Talk to Anastasya</p>", output)

    def test_chinese_talk_to_uses_the_name_slot(self) -> None:
        result = quest_format.classify_dialogue(
            pd.DataFrame(
                {
                    "header": ["Optional Dialogue: Talk to Anastasya"],
                    "text": [""],
                }
            ),
            field_label_map = {
                "Optional Dialogue: Talk to": "可选对话：与\u3000对话",
            },
            speaker_map = {"Anastasya": "阿纳斯塔西娅"},
            target_language = "CHS",
            prompt_headers = True,
        )

        self.assertEqual(
            result.defaults["optional"]["Optional Dialogue: Talk to Anastasya"],
            "可选对话：与阿纳斯塔西娅对话",
        )

    def test_japanese_uses_separate_speaker_and_phrase_paragraphs(self) -> None:
        result = quest_format.classify_dialogue(
            pd.DataFrame({"header": ["Katheryne"], "text": ["Hello"]}),
            prompt_variables = False,
            prompt_headers = False,
        )

        japanese_output = quest_format.format_dialogue(
            result.df,
            "JP",
            target_language = "JP",
        )

        self.assertIn(
            "<strong>Katheryne: </strong></span></p><p>Hello</p>",
            japanese_output,
        )

    def test_repeating_speaker_lines_use_separate_paragraphs_in_russian(self) -> None:
        result = quest_format.classify_dialogue(
            pd.DataFrame(
                {
                    "header": ["Anastasya", "Anastasya", "Paimon"],
                    "text": ["First line.", "Second line.", "Paimon line."],
                }
            ),
            prompt_variables = False,
            prompt_headers = False,
        )

        output = quest_format.format_dialogue(
            result.df,
            "RU",
            collapse_speakers = True,
        )

        self.assertIn(
            "<strong>Anastasya: </strong></span>"
            "<br>First line.</p><p>Second line.</p>",
            output,
        )
        self.assertEqual(output.count("Anastasya"), 1)
        self.assertIn("Paimon line.", output)

    def test_repeating_speaker_lines_use_separate_paragraphs_in_japanese(self) -> None:
        result = quest_format.classify_dialogue(
            pd.DataFrame(
                {
                    "header": ["Anastasya", "Anastasya"],
                    "text": ["First line.", "Second line."],
                }
            ),
            prompt_variables = False,
            prompt_headers = False,
        )

        output = quest_format.format_dialogue(
            result.df,
            "JP",
            target_language = "JP",
            collapse_speakers = True,
        )

        self.assertIn(
            "<strong>Anastasya: </strong></span>"
            "</p><p>First line.</p><p>Second line.</p>",
            output,
        )
        self.assertEqual(output.count("Anastasya"), 1)

    def test_repeating_speaker_lines_stay_separate_by_default(self) -> None:
        result = quest_format.classify_dialogue(
            pd.DataFrame(
                {
                    "header": ["Anastasya", "Anastasya"],
                    "text": ["First line.", "Second line."],
                }
            ),
            prompt_variables = False,
            prompt_headers = False,
        )

        output = quest_format.format_dialogue(result.df, "RU")

        self.assertEqual(output.count("Anastasya"), 2)
        self.assertIn("First line.</p>", output)
        self.assertIn("Second line.</p>", output)

    def test_repeating_speaker_lines_collapse_with_the_english_preset(self) -> None:
        result = quest_format.classify_dialogue(
            pd.DataFrame(
                {
                    "header": ["Paimon", "Paimon"],
                    "text": ["First line.", "Second line."],
                }
            ),
            prompt_variables = False,
            prompt_headers = False,
        )

        output = quest_format.format_dialogue(
            result.df,
            "EN",
            collapse_speakers = True,
        )

        self.assertIn("Paimon: </span>First line.<br>Second line.</p>", output)
        self.assertEqual(output.count("Paimon"), 1)

    def test_blank_row_prevents_speaker_collapsing(self) -> None:
        result = quest_format.classify_dialogue(
            pd.DataFrame(
                {
                    "header": ["Anastasya", "", "Anastasya"],
                    "text": ["First line.", "", "Second line."],
                }
            ),
            prompt_variables = False,
            prompt_headers = False,
        )

        output = quest_format.format_dialogue(
            result.df,
            "RU",
            collapse_speakers = True,
        )

        self.assertEqual(output.count("Anastasya"), 2)

    def test_format_dialogue_balances_tables(self) -> None:
        result = quest_format.classify_dialogue(pd.DataFrame(DIALOGUE_ROWS))

        output = quest_format.format_dialogue(result.df, "RU")

        self.assertEqual(output.count("<table>"), output.count("</table>"))

    def test_consecutive_action_rows_share_one_table(self) -> None:
        result = quest_format.classify_dialogue(
            pd.DataFrame(
                {
                    "header": ["", "", "", "Katheryne"],
                    "text": ["Line one", "Line two", "Line three", "Hello"],
                }
            ),
            prompt_variables = False,
            prompt_headers = False,
        )

        output = quest_format.format_dialogue(result.df, "EN")

        self.assertEqual(output.count("<table>"), 1)

        table_start = output.index("<table>")
        table_end = output.index("</table>") + len("</table>")
        action_table = output[table_start:table_end]

        for line in ("Line one", "Line two", "Line three"):
            self.assertIn(line, action_table)

    def test_actions_separated_by_blank_use_separate_tables(self) -> None:
        result = quest_format.classify_dialogue(
            pd.DataFrame(
                {
                    "header": ["", "", "", ""],
                    "text": ["Line one", "Line two", "", "Line three"],
                }
            ),
            prompt_variables = False,
            prompt_headers = False,
        )

        output = quest_format.format_dialogue(result.df, "EN")

        self.assertEqual(output.count("<table>"), 2)

    def test_japanese_narration_has_no_separators(self) -> None:
        result = quest_format.classify_dialogue(
            pd.DataFrame(
                {
                    "header": ["Paimon", "", "", "", "Paimon"],
                    "text": ["Before", "", "Narration", "", "After"],
                }
            ),
            target_language = "JP",
            prompt_variables = False,
            prompt_headers = False,
        )

        output = quest_format.format_dialogue(
            result.df,
            "JP",
            target_language = "JP",
        )

        before = output[output.find("Before"):output.find("Narration")]
        after = output[output.find("Narration"):output.find("After")]

        self.assertEqual(before.count("<p></p>"), 0)
        self.assertEqual(after.count("<p></p>"), 0)

    def test_japanese_dialogue_before_narration_has_no_leading_separator(self) -> None:
        result = quest_format.classify_dialogue(
            pd.DataFrame(
                {
                    "header": ["Paimon", ""],
                    "text": ["Before", "Narration"],
                }
            ),
            target_language = "JP",
            prompt_variables = False,
            prompt_headers = False,
        )

        output = quest_format.format_dialogue(
            result.df,
            "JP",
            target_language = "JP",
        )

        before = output[output.find("Before"):output.find("Narration")]

        self.assertNotIn("<p></p>", before)

    def test_japanese_condition_attaches_to_following_narration(self) -> None:
        result = quest_format.classify_dialogue(
            pd.DataFrame(
                {
                    "header": [
                        "",
                        "(If condition)",
                        "",
                        "(If next condition)",
                        "",
                    ],
                    "text": [
                        "Before narration",
                        "",
                        "Narration one",
                        "",
                        "Narration two",
                    ],
                }
            ),
            target_language = "JP",
            prompt_variables = False,
            prompt_headers = False,
        )

        output = quest_format.format_dialogue(
            result.df,
            "JP",
            target_language = "JP",
        )

        condition_end = output.find("(If condition)") + len("(If condition)")
        narration_start = output.find("Narration one")
        between = output[condition_end:narration_start]

        self.assertNotIn("<p></p>", between)

        narration_end = output.find("</table>", narration_start)
        next_condition = output.find("(If next condition)")
        after = output[narration_end:next_condition]

        self.assertNotIn("<p></p>", after)

    def test_japanese_objective_attaches_to_following_narration(self) -> None:
        result = quest_format.classify_dialogue(
            pd.DataFrame(
                {
                    "header": ["Quest Objective", "", "Paimon"],
                    "text": ["Talk to Verna", "Narration line", "After"],
                }
            ),
            target_language = "JP",
            prompt_variables = False,
            prompt_headers = False,
        )

        output = quest_format.format_dialogue(
            result.df,
            "JP",
            target_language = "JP",
        )

        objective_end = output.find("Talk to Verna") + len("Talk to Verna")
        narration_start = output.find("Narration line")
        between = output[objective_end:narration_start]

        self.assertNotIn("<p></p>", between)

        narration_end = output.find("</table>", narration_start)
        after = output[narration_end:output.find("After")]

        self.assertNotIn("<p></p>", after)

    def test_japanese_narration_keeps_a_separator_before_an_objective(self) -> None:
        result = quest_format.classify_dialogue(
            pd.DataFrame(
                {
                    "header": ["", "", "Quest Objective"],
                    "text": ["Narration line", "", "Do the thing"],
                }
            ),
            target_language = "JP",
            prompt_variables = False,
            prompt_headers = False,
        )

        output = quest_format.format_dialogue(
            result.df,
            "JP",
            target_language = "JP",
        )

        narration_end = output.find("</table>", output.find("Narration line"))
        objective_start = output.find("Do the thing")
        between = output[narration_end:objective_start]

        self.assertIn("<p></p>", between)

    def test_japanese_objective_first_has_no_separator(self) -> None:
        result = quest_format.classify_dialogue(
            pd.DataFrame(
                {
                    "header": ["Quest Objective", "Paimon"],
                    "text": ["Do the thing", "After"],
                }
            ),
            target_language = "JP",
            prompt_variables = False,
            prompt_headers = False,
        )

        output = quest_format.format_dialogue(
            result.df,
            "JP",
            target_language = "JP",
        )

        objective_start = output.find("Do the thing")

        self.assertNotIn("<p></p>", output[:objective_start])

    def test_japanese_objective_has_no_following_separator(self) -> None:
        result = quest_format.classify_dialogue(
            pd.DataFrame(
                {
                    "header": ["Quest Objective", "", "Paimon"],
                    "text": ["Do the thing", "", "After"],
                }
            ),
            target_language = "JP",
            prompt_variables = False,
            prompt_headers = False,
        )

        output = quest_format.format_dialogue(
            result.df,
            "JP",
            target_language = "JP",
        )

        objective_end = output.find(
            "</table>",
            output.find("Do the thing"),
        )
        dialogue_start = output.find("After")
        between = output[objective_end:dialogue_start]

        self.assertNotIn("<p></p>", between)

    def test_condition_between_choice_branches_is_outside_previous_table(self) -> None:
        result = quest_format.classify_dialogue(
            pd.DataFrame(
                {
                    "header": [
                        "Choice",
                        "1. Traveler",
                        "Alia",
                        "(If condition)",
                        "2. Traveler",
                        "Paimon",
                    ],
                    "text": [
                        "",
                        "First branch",
                        "First dialogue",
                        "",
                        "Second branch",
                        "Second dialogue",
                    ],
                }
            ),
            prompt_variables = False,
            prompt_headers = False,
        )

        output = quest_format.format_dialogue(result.df, "EN")

        self.assertEqual(output.count("<table>"), 2)

        first_table_start = output.index("<table>")
        first_table_end = output.index("</table>") + len("</table>")
        first_table = output[first_table_start:first_table_end]

        self.assertNotIn("(If condition)", first_table)

        condition_index = output.index("(If condition)")
        second_table_index = output.index("<table>", first_table_end)

        self.assertGreater(condition_index, first_table_end)
        self.assertLess(condition_index, second_table_index)

    def test_consecutive_conditions_before_choice_branch_are_outside(self) -> None:
        result = quest_format.classify_dialogue(
            pd.DataFrame(
                {
                    "header": [
                        "Choice",
                        "1. Traveler",
                        "Alia",
                        "(If condition A)",
                        "(If condition B)",
                        "2. Traveler",
                        "Paimon",
                    ],
                    "text": [
                        "",
                        "First branch",
                        "First dialogue",
                        "",
                        "",
                        "Second branch",
                        "Second dialogue",
                    ],
                }
            ),
            prompt_variables = False,
            prompt_headers = False,
        )

        output = quest_format.format_dialogue(result.df, "EN")

        first_table_end = output.index("</table>") + len("</table>")
        first_table = output[:first_table_end]

        self.assertNotIn("(If condition A)", first_table)
        self.assertNotIn("(If condition B)", first_table)
        self.assertLess(
            output.index("(If condition A)"),
            output.index("(If condition B)"),
        )
        self.assertLess(
            output.index("(If condition B)"),
            output.index("<table>", first_table_end),
        )

    def test_condition_before_dialogue_stays_inside_choice_table(self) -> None:
        result = quest_format.classify_dialogue(
            pd.DataFrame(
                {
                    "header": ["Choice", "1. Traveler", "Alia", "(If condition)", "Alia"],
                    "text": ["", "First branch", "First dialogue", "", "Conditional dialogue"],
                }
            ),
            prompt_variables = False,
            prompt_headers = False,
        )

        output = quest_format.format_dialogue(result.df, "EN")

        self.assertEqual(output.count("<table>"), 1)

        table_start = output.index("<table>")
        table_end = output.index("</table>") + len("</table>")
        choice_table = output[table_start:table_end]

        self.assertIn("(If condition)", choice_table)
        self.assertIn("Conditional dialogue", choice_table)

    def test_return_to_option_selection_stays_inside_choice_table(self) -> None:
        result = quest_format.classify_dialogue(
            pd.DataFrame(
                {
                    "header": [
                        "Choice",
                        "1. Traveler",
                        "Alia",
                        "(Return to option selection)",
                        "2. Traveler",
                        "Paimon",
                    ],
                    "text": [
                        "",
                        "First branch",
                        "First dialogue",
                        "",
                        "Second branch",
                        "Second dialogue",
                    ],
                }
            ),
            prompt_variables = False,
            prompt_headers = False,
        )

        output = quest_format.format_dialogue(result.df, "EN")

        self.assertEqual(output.count("<table>"), 2)

        first_table_end = output.index("</table>") + len("</table>")
        first_table = output[:first_table_end]

        self.assertIn("(Return to option selection)", first_table)
        self.assertNotIn("Second branch", first_table)

        second_table_start = output.index("<table>", first_table_end)
        self.assertLess(
            output.index("(Return to option selection)"),
            first_table_end,
        )
        self.assertGreater(
            output.index("Second branch"),
            second_table_start,
        )

    def test_translated_condition_still_closes_the_choice_table(self) -> None:
        result = quest_format.classify_dialogue(
            pd.DataFrame(
                {
                    "header": [
                        "Choice",
                        "1. Traveler",
                        "Alia",
                        "(If condition)",
                        "2. Traveler",
                        "Paimon",
                    ],
                    "text": [
                        "",
                        "First branch",
                        "First dialogue",
                        "",
                        "Second branch",
                        "Second dialogue",
                    ],
                }
            ),
            prompt_variables = False,
            prompt_headers = False,
        )

        quest_format.apply_translations(
            result.df,
            {"conditions": {"(If condition)": "(Если условие)"}},
            result.defaults,
        )
        output = quest_format.format_dialogue(result.df, "EN")

        first_table_end = output.index("</table>") + len("</table>")
        first_table = output[:first_table_end]

        self.assertNotIn("(Если условие)", first_table)
        self.assertGreater(
            output.index("(Если условие)"),
            first_table_end,
        )

    def test_bold_action_rows_are_wrapped_in_strong(self) -> None:
        result = quest_format.classify_dialogue(
            pd.DataFrame(
                {
                    "header": ["", "", "Katheryne"],
                    "text": ["Bold action", "Normal action", "Hello"],
                    "bold": [True, False, False],
                }
            ),
            prompt_variables = False,
            prompt_headers = False,
        )

        output = quest_format.format_dialogue(result.df, "EN")

        self.assertIn("<strong>Bold action</strong>", output)
        self.assertIn("Normal action", output)
        self.assertNotIn("<strong>Normal action</strong>", output)
        self.assertNotIn("<strong>Hello</strong>", output)

    def test_japanese_bold_action_rows_are_not_wrapped_in_strong(self) -> None:
        result = quest_format.classify_dialogue(
            pd.DataFrame(
                {
                    "header": ["", "", "カーヤ"],
                    "text": ["Bold action", "Normal action", "Hello"],
                    "bold": [True, False, False],
                }
            ),
            target_language = "JP",
            prompt_variables = False,
            prompt_headers = False,
        )

        output = quest_format.format_dialogue(
            result.df,
            "RU",
            target_language = "JP",
        )

        self.assertNotIn("<strong>Bold action</strong>", output)
        self.assertIn("Bold action", output)

    def test_japanese_conditions_and_stage_directions_are_not_italic(
        self,
    ) -> None:
        headings = [
            "While moving in stealthily",
            "(Catch up to the thief)",
            '(Obtain "Blue Key")',
        ]
        result = quest_format.classify_dialogue(
            pd.DataFrame(
                {
                    "header": headings + ["ヤフォダ"],
                    "text": ["", "", "", "Line"],
                }
            ),
            target_language = "JP",
            prompt_variables = False,
            prompt_headers = False,
        )

        output = quest_format.format_dialogue(
            result.df,
            "RU",
            target_language = "JP",
        )

        for heading in headings:
            self.assertIn("<p>%s</p>" % heading, output)
            self.assertNotIn("<em>%s</em>" % heading, output)

        english_result = quest_format.classify_dialogue(
            pd.DataFrame({"header": ["While moving in stealthily"], "text": [""]}),
            prompt_variables = False,
            prompt_headers = False,
        )

        english_output = quest_format.format_dialogue(english_result.df, "EN")
        self.assertIn(
            "<p><em>While moving in stealthily</em></p>",
            english_output,
        )

    def test_german_gender_pairs_are_converted_male_first(self) -> None:
        result = quest_format.classify_dialogue(
            pd.DataFrame(
                {
                    "header": ["Paimon"],
                    "text": ["{F#Die Beraterin}{M#Der Berater}"],
                }
            ),
            target_language = "DE",
            prompt_variables = False,
            prompt_headers = False,
        )

        output = quest_format.format_dialogue(
            result.df,
            "EN",
            target_language = "DE",
        )

        self.assertIn("Der Berater/Die Beraterin", output)
        self.assertNotIn("{F#", output)

    def test_german_gender_pairs_reverse_order_still_male_first(self) -> None:
        result = quest_format.classify_dialogue(
            pd.DataFrame(
                {
                    "header": ["Paimon"],
                    "text": ["{M#Der Berater}{F#Die Beraterin}"],
                }
            ),
            target_language = "DE",
            prompt_variables = False,
            prompt_headers = False,
        )

        output = quest_format.format_dialogue(
            result.df,
            "EN",
            target_language = "DE",
        )

        self.assertIn("Der Berater/Die Beraterin", output)

    def test_gender_mode_none_keeps_pairs_untouched(self) -> None:
        result = quest_format.classify_dialogue(
            pd.DataFrame(
                {
                    "header": ["Paimon"],
                    "text": ["{F#Die Beraterin}{M#Der Berater}"],
                }
            ),
            target_language = "JP",
            gender_mode = "None",
            prompt_variables = False,
            prompt_headers = False,
        )

        output = quest_format.format_dialogue(
            result.df,
            "EN",
            target_language = "JP",
            gender_mode = "None",
        )

        self.assertIn("{F#Die Beraterin}{M#Der Berater}", output)

    def test_other_languages_use_male_first_by_default(self) -> None:
        result = quest_format.classify_dialogue(
            pd.DataFrame(
                {
                    "header": ["Paimon"],
                    "text": ["{F#Die Beraterin}{M#Der Berater}"],
                }
            ),
            target_language = "KR",
            prompt_variables = False,
            prompt_headers = False,
        )

        output = quest_format.format_dialogue(
            result.df,
            "EN",
            target_language = "KR",
        )

        self.assertIn("Der Berater/Die Beraterin", output)

    def test_korean_location_is_not_bold(self) -> None:
        result = quest_format.classify_dialogue(
            pd.DataFrame({"header": ["Snezhnaya"], "text": [""]}),
            location_keys = {"Snezhnaya"},
            prompt_variables = False,
            prompt_headers = False,
        )

        output = quest_format.format_dialogue(
            result.df,
            "KR",
            target_language = "KR",
        )

        self.assertIn(
            '<p><span style="color: rgb(236, 229, 216);">Snezhnaya</span></p>',
            output,
        )
        self.assertNotIn("<strong>Snezhnaya</strong>", output)

    def test_korean_description_and_objective_share_one_table(self) -> None:
        result = quest_format.classify_dialogue(
            pd.DataFrame(
                {
                    "header": ["Quest Description", "Quest Objective", "", "Paimon"],
                    "text": ["Desc", "Obj", "", "Hello"],
                }
            ),
            prompt_variables = False,
            prompt_headers = True,
        )

        quest_format.apply_translations(result.df, {}, result.defaults)
        output = quest_format.format_dialogue(
            result.df,
            "KR",
            target_language = "KR",
        )

        self.assertEqual(output.count("<table>"), 1)

        table_start = output.index("<table>")
        table_end = output.index("</table>") + len("</table>")
        meta_table = output[table_start:table_end]

        self.assertIn("Desc", meta_table)
        self.assertIn("Obj", meta_table)

        # A blank line separates the meta table from the dialogue.
        self.assertIn("</table>", output)
        self.assertIn("</table>\n                            <p></p>", output)

    def test_korean_action_text_is_bold_without_a_table(self) -> None:
        result = quest_format.classify_dialogue(
            pd.DataFrame(
                {
                    "header": ["Paimon", "", "Paimon"],
                    "text": ["Hello", "A description", "Bye"],
                }
            ),
            prompt_variables = False,
            prompt_headers = False,
        )

        output = quest_format.format_dialogue(
            result.df,
            "KR",
            target_language = "KR",
        )

        self.assertIn(
            '<p><span style="color: rgb(255, 255, 255);">'
            "<strong>A description</strong></span></p>",
            output,
        )
        self.assertNotIn("<table>", output)

    def test_korean_choice_speaker_is_yellow(self) -> None:
        result = quest_format.classify_dialogue(
            pd.DataFrame(
                {"header": ["Choice", "1. Traveler"], "text": ["", "Option"]}
            ),
            prompt_variables = False,
            prompt_headers = False,
        )

        output = quest_format.format_dialogue(
            result.df,
            "KR",
            target_language = "KR",
        )

        self.assertIn(
            '<span style="color: rgba(255, 214, 128, 1);">Traveler</span>'
            '<span style="color: rgba(255, 255, 255, 0.45);">:</span> '
            '<span style="color: rgba(255, 255, 255, 0.45);">Option</span>',
            output,
        )

    def test_korean_optional_header_is_inside_the_table(self) -> None:
        result = quest_format.classify_dialogue(
            pd.DataFrame(
                {
                    "header": ["Optional Dialogue: Talk to Anastasya", "Anastasya"],
                    "text": ["", "Hello"],
                }
            ),
            prompt_variables = False,
            prompt_headers = False,
        )

        output = quest_format.format_dialogue(
            result.df,
            "KR",
            target_language = "KR",
        )

        table_start = output.index("<table>")
        table_end = output.index("</table>") + len("</table>")
        table = output[table_start:table_end]

        self.assertIn(
            '<span style="color: rgba(255, 214, 128, 1);">'
            "<strong>Optional Dialogue: Talk to Anastasya</strong></span>",
            table,
        )
        self.assertIn(
            '<span style="color: rgba(255, 214, 128, 1);">Anastasya</span>',
            table,
        )

    def test_korean_traveler_speaker_is_white(self) -> None:
        result = quest_format.classify_dialogue(
            pd.DataFrame({"header": ["여행자"], "text": ["Hello"]}),
            prompt_variables = False,
            prompt_headers = False,
        )

        output = quest_format.format_dialogue(
            result.df,
            "KR",
            target_language = "KR",
        )

        self.assertIn(
            '<span style="color: rgb(255, 255, 255);">여행자</span>'
            '<span style="color: rgba(255, 255, 255, 0.45);">:</span> '
            '<span style="color: rgba(255, 255, 255, 0.45);">Hello</span>',
            output,
        )

    def test_japanese_choice_options_group_across_blank_rows(self) -> None:
        result = quest_format.classify_dialogue(
            pd.DataFrame(
                {
                    "header": [
                        "Choice",
                        "1. Traveler",
                        "",
                        "2. Traveler",
                        "",
                        "3. Traveler",
                    ],
                    "text": ["", "One", "", "Two", "", "Three"],
                }
            ),
            prompt_variables = False,
            prompt_headers = False,
        )

        output = quest_format.format_dialogue(
            result.df,
            "RU",
            target_language = "JP",
        )

        self.assertEqual(output.count("<table>"), 1)

        table_start = output.index("<table>")
        table_end = output.index("</table>") + len("</table>")
        choice_table = output[table_start:table_end]

        self.assertEqual(choice_table.count("<tr>"), 3)
        for line in ("One", "Two", "Three"):
            self.assertIn(line, choice_table)

    def test_japanese_optional_dialogue_has_no_leading_blank(self) -> None:
        result = quest_format.classify_dialogue(
            pd.DataFrame(
                {
                    "header": ["Optional Dialogue: Talk to Anastasya", "Anastasya"],
                    "text": ["", "Hello"],
                }
            ),
            prompt_variables = False,
            prompt_headers = False,
        )

        output = quest_format.format_dialogue(
            result.df,
            "RU",
            target_language = "JP",
        )

        table_start = output.index("<table>")
        table_end = output.index("</table>") + len("</table>")
        table = output[table_start:table_end]

        self.assertNotIn("<p></p>", table)

    def test_japanese_choice_has_no_blank_lines_around_it(self) -> None:
        result = quest_format.classify_dialogue(
            pd.DataFrame(
                {
                    "header": [
                        "Anastasya",
                        "",
                        "Choice",
                        "1. Traveler",
                        "",
                        "Anastasya",
                    ],
                    "text": ["Intro", "", "", "Option", "", "Outro"],
                }
            ),
            target_language = "JP",
            prompt_variables = False,
            prompt_headers = False,
        )

        output = quest_format.format_dialogue(
            result.df,
            "RU",
            target_language = "JP",
        )

        compact = "".join(output.split())

        self.assertNotIn("</p><p></p><table>", compact)
        self.assertNotIn("</table><p></p><p>", compact)

    def test_japanese_choice_with_response_has_no_blank_after(self) -> None:
        result = quest_format.classify_dialogue(
            pd.DataFrame(
                {
                    "header": [
                        "Choice",
                        "1. Traveler",
                        "Paimon",
                        "",
                        "Paimon",
                    ],
                    "text": ["", "Option", "Response", "", "Next"],
                }
            ),
            target_language = "JP",
            prompt_variables = False,
            prompt_headers = False,
        )

        output = quest_format.format_dialogue(
            result.df,
            "RU",
            target_language = "JP",
        )

        compact = "".join(output.split())

        self.assertNotIn("</table><p></p>", compact)
        self.assertIn("Next", output)

    def test_japanese_traveler_dialogue_uses_its_own_box(self) -> None:
        result = quest_format.classify_dialogue(
            pd.DataFrame(
                {
                    "header": ["Paimon", "旅人", "旅人"],
                    "text": ["Question?", "Line one", "Line two"],
                }
            ),
            target_language = "JP",
            prompt_variables = False,
            prompt_headers = False,
        )

        output = quest_format.format_dialogue(
            result.df,
            "RU",
            target_language = "JP",
            traveler_name = "旅人",
        )

        self.assertEqual(output.count("<table>"), 2)
        self.assertIn(
            '<p><span style="color: rgb(255, 255, 255);">'
            "<strong>旅人: </strong>Line one</span></p>",
            output,
        )
        self.assertIn(
            '<p><span style="color: rgb(255, 255, 255);">'
            "<strong>旅人: </strong>Line two</span></p>",
            output,
        )

    def test_japanese_travelers_twin_is_not_treated_as_traveler(self) -> None:
        result = quest_format.classify_dialogue(
            pd.DataFrame(
                {
                    "header": [
                        "Traveler's Twin",
                        "Traveler",
                        "旅人",
                        "Traveler (Girl)",
                    ],
                    "text": [
                        "Twin line",
                        "Player line",
                        "Localized line",
                        "Other line",
                    ],
                }
            ),
            target_language = "JP",
            prompt_variables = False,
            prompt_headers = False,
        )

        output = quest_format.format_dialogue(
            result.df,
            "RU",
            target_language = "JP",
            traveler_name = "旅人",
        )

        self.assertIn(
            '<p><span style="color: rgb(255, 255, 255);">'
            "<strong>Traveler's Twin: </strong></span></p><p>Twin line</p>",
            output,
        )
        self.assertNotIn(
            "Traveler's Twin: </strong>Twin line</span>",
            output,
        )
        self.assertIn(
            '<p><span style="color: rgb(255, 255, 255);">'
            "<strong>Traveler: </strong>Player line</span></p>",
            output,
        )
        self.assertIn(
            '<p><span style="color: rgb(255, 255, 255);">'
            "<strong>旅人: </strong>Localized line</span></p>",
            output,
        )
        self.assertIn(
            '<p><span style="color: rgb(255, 255, 255);">'
            "<strong>Traveler (Girl): </strong></span></p><p>Other line</p>",
            output,
        )

    def test_japanese_choice_branches_share_one_table(self) -> None:
        result = quest_format.classify_dialogue(
            pd.DataFrame(
                {
                    "header": ["Choice", "1. Traveler", "2. Traveler", "Paimon"],
                    "text": ["", "First option", "Second option", "Response"],
                }
            ),
            prompt_variables = False,
            prompt_headers = False,
        )

        output = quest_format.format_dialogue(
            result.df,
            "RU",
            target_language = "JP",
        )

        self.assertEqual(output.count("<table>"), 1)

        table_start = output.index("<table>")
        table_end = output.index("</table>") + len("</table>")
        choice_table = output[table_start:table_end]

        self.assertEqual(choice_table.count("<tr>"), 2)
        self.assertIn("First option", choice_table)
        self.assertIn("Second option", choice_table)
        self.assertIn("Response", choice_table)

    def test_japanese_choice_response_gets_a_line_break(self) -> None:
        result = quest_format.classify_dialogue(
            pd.DataFrame(
                {
                    "header": ["Choice", "1. Traveler", "Paimon"],
                    "text": ["", "First option", "Response"],
                }
            ),
            prompt_variables = False,
            prompt_headers = False,
        )

        output = quest_format.format_dialogue(
            result.df,
            "RU",
            target_language = "JP",
        )

        self.assertIn("<p></p><p><span", output)

    def test_japanese_gendered_note_is_prepended(self) -> None:
        result = quest_format.classify_dialogue(
            pd.DataFrame({"header": ["Paimon"], "text": ["{M#俺}{F#私}だ"]}),
            target_language = "JP",
            prompt_variables = False,
            prompt_headers = False,
        )

        self.assertTrue(result.has_gendered_content)

        output = quest_format.format_dialogue(
            result.df,
            "RU",
            target_language = "JP",
            show_gendered_note = True,
        )

        self.assertTrue(output.startswith("<p>※主人公に空、蛍"))

        note_end = output.find("</p>", output.find("※主人公に空、蛍"))
        dialogue_start = output.find("Paimon:")

        between = output[note_end:dialogue_start]

        self.assertIn("<p></p><hr><p></p>", between)

        without_note = quest_format.format_dialogue(
            result.df,
            "RU",
            target_language = "JP",
        )

        self.assertNotIn("※主人公に空、蛍", without_note)

    def test_japanese_gender_pairs_use_symbols(self) -> None:
        result = quest_format.classify_dialogue(
            pd.DataFrame({"header": ["Paimon"], "text": ["{M#俺}{F#私}たち"]}),
            target_language = "JP",
            prompt_variables = False,
            prompt_headers = False,
        )

        output = quest_format.format_dialogue(
            result.df,
            "RU",
            target_language = "JP",
        )

        self.assertIn("(♂俺 ♀私)たち", output)

        reversed_output = quest_format.format_dialogue(
            result.df,
            "RU",
            target_language = "JP",
            gender_mode = "F/M",
        )

        self.assertIn("(♀私 ♂俺)たち", reversed_output)

    def test_japanese_gender_pair_merges_forms_of_address(self) -> None:
        result = quest_format.classify_dialogue(
            pd.DataFrame(
                {
                    "header": ["Paimon"],
                    "text": [
                        "{M#それは君にとって、何を意味するの？}"
                        "{F#それはあなたにとって、何を意味するの？}"
                    ],
                }
            ),
            target_language = "JP",
            prompt_variables = False,
            prompt_headers = False,
        )

        output = quest_format.format_dialogue(
            result.df,
            "RU",
            target_language = "JP",
        )

        self.assertIn(
            "それは(♂君 ♀あなた)にとって、何を意味するの？",
            output,
        )

        reversed_output = quest_format.format_dialogue(
            result.df,
            "RU",
            target_language = "JP",
            gender_mode = "F/M",
        )

        self.assertIn(
            "それは(♀あなた ♂君)にとって、何を意味するの？",
            reversed_output,
        )

    def test_japanese_gender_pair_merges_multiple_differences(self) -> None:
        result = quest_format.classify_dialogue(
            pd.DataFrame(
                {
                    "header": ["Paimon"],
                    "text": [
                        "{M#俺も妹を見つけたい…}"
                        "{F#私もお兄ちゃんを見つけたい…}"
                    ],
                }
            ),
            target_language = "JP",
            prompt_variables = False,
            prompt_headers = False,
        )

        output = quest_format.format_dialogue(
            result.df,
            "RU",
            target_language = "JP",
        )

        self.assertIn(
            "(♂俺 ♀私)も(♂妹 ♀お兄ちゃん)を見つけたい…",
            output,
        )

    def test_japanese_gender_pair_merges_sentence_endings(self) -> None:
        result = quest_format.classify_dialogue(
            pd.DataFrame(
                {
                    "header": ["Paimon"],
                    "text": [
                        "{M#さっきの一撃、さすがだね。}"
                        "{F#さっきの一撃、さすがだったよ。}"
                    ],
                }
            ),
            target_language = "JP",
            prompt_variables = False,
            prompt_headers = False,
        )

        output = quest_format.format_dialogue(
            result.df,
            "RU",
            target_language = "JP",
        )

        self.assertIn(
            "さっきの一撃、(♂さすがだね。 ♀さすがだったよ。)",
            output,
        )

    def test_japanese_gender_pair_merges_additional_words(self) -> None:
        result = quest_format.classify_dialogue(
            pd.DataFrame(
                {
                    "header": ["Paimon"],
                    "text": [
                        "{M#あれを持ってきて。}"
                        "{F#あれを持ってきてくれ。}"
                    ],
                }
            ),
            target_language = "JP",
            prompt_variables = False,
            prompt_headers = False,
        )

        output = quest_format.format_dialogue(
            result.df,
            "RU",
            target_language = "JP",
        )

        self.assertIn(
            "あれを(♂持ってきて。 ♀持ってきてくれ。)",
            output,
        )

    def test_japanese_gender_pair_merges_multiple_name_changes(self) -> None:
        result = quest_format.classify_dialogue(
            pd.DataFrame(
                {
                    "header": ["Paimon"],
                    "text": [
                        "{M#私だってお兄ちゃんを抱きしめてた}"
                        "{F#俺だって蛍を抱きしめてた}"
                    ],
                }
            ),
            target_language = "JP",
            prompt_variables = False,
            prompt_headers = False,
        )

        output = quest_format.format_dialogue(
            result.df,
            "RU",
            target_language = "JP",
        )

        self.assertIn(
            "(♂私 ♀俺)だって(♂お兄ちゃん ♀蛍)を抱きしめてた",
            output,
        )

    def test_japanese_gender_pair_keeps_honorific_prefix_with_the_name(self) -> None:
        result = quest_format.classify_dialogue(
            pd.DataFrame(
                {
                    "header": ["Paimon"],
                    "text": [
                        "{M#お兄ちゃんと行く}{F#お姉ちゃんと行く}"
                    ],
                }
            ),
            target_language = "JP",
            prompt_variables = False,
            prompt_headers = False,
        )

        output = quest_format.format_dialogue(
            result.df,
            "RU",
            target_language = "JP",
        )

        self.assertIn(
            "(♂お兄ちゃん ♀お姉ちゃん)と行く",
            output,
        )

    def test_japanese_gender_pair_keeps_enclosing_brackets_outside(self) -> None:
        result = quest_format.classify_dialogue(
            pd.DataFrame(
                {
                    "header": ["Paimon"],
                    "text": [
                        "{M#（お兄ちゃん）}{F#（蛍）}"
                    ],
                }
            ),
            target_language = "JP",
            prompt_variables = False,
            prompt_headers = False,
        )

        output = quest_format.format_dialogue(
            result.df,
            "RU",
            target_language = "JP",
        )

        self.assertIn("（(♂お兄ちゃん ♀蛍)）", output)

    def test_japanese_gender_pair_merge_is_used_for_variable_defaults(
        self,
    ) -> None:
        token = "{M#それは君にとって、何を意味するの？}{F#それはあなたにとって、何を意味するの？}"
        result = quest_format.classify_dialogue(
            pd.DataFrame({"header": ["Paimon"], "text": [token]}),
            target_language = "JP",
            prompt_variables = True,
            prompt_headers = False,
        )

        self.assertEqual(
            result.defaults["variables"][token],
            "それは(♂君 ♀あなた)にとって、何を意味するの？",
        )

    def test_japanese_gender_pair_falls_back_for_different_lines(self) -> None:
        male = (
            "そっか…へへっ、何しろあんなことがあったんだし、"
            "多少なりとも成長しとかないとね。"
        )
        female = "そ、そう…？てっきり、今のあたしの格好をからかわれるかと…"
        result = quest_format.classify_dialogue(
            pd.DataFrame(
                {
                    "header": ["Paimon"],
                    "text": ["{M#%s}{F#%s}" % (male, female)],
                }
            ),
            target_language = "JP",
            prompt_variables = False,
            prompt_headers = False,
        )

        output = quest_format.format_dialogue(
            result.df,
            "RU",
            target_language = "JP",
        )

        self.assertIn("(♂%s ♀%s)" % (male, female), output)

    def test_japanese_gender_pair_with_markup_keeps_whole_variants(self) -> None:
        result = quest_format.classify_dialogue(
            pd.DataFrame(
                {
                    "header": ["Paimon"],
                    "text": [
                        "{M#<color=#FF0000>俺</color>だ}{F#<color=#FF0000>私</color>だ}"
                    ],
                }
            ),
            target_language = "JP",
            prompt_variables = False,
            prompt_headers = False,
        )

        output = quest_format.format_dialogue(
            result.df,
            "RU",
            target_language = "JP",
        )

        self.assertIn(
            "(♂<span style=\"color: rgb(255, 0, 0);\">俺</span>だ "
            "♀<span style=\"color: rgb(255, 0, 0);\">私</span>だ)",
            output,
        )

    def test_japanese_nickname_uses_the_player_name_placeholder(self) -> None:
        result = quest_format.classify_dialogue(
            pd.DataFrame({"header": ["Paimon"], "text": ["{NICKNAME}、こんにちは"]}),
            speaker_map = {"Traveler": "旅人"},
            target_language = "JP",
            prompt_variables = True,
            prompt_headers = False,
        )

        self.assertEqual(
            result.defaults["variables"]["{NICKNAME}"],
            "(プレイヤー名)",
        )

    def test_japanese_compound_locations_reverse_the_order(self) -> None:
        result = quest_format.classify_dialogue(
            pd.DataFrame(
                {"header": ["Zapolyarny Palace, Snezhnaya"], "text": [""]}
            ),
            location_map = {
                "Zapolyarny Palace": "ザポリャールヌイ宮殿",
                "Snezhnaya": "スネージナヤ",
            },
            target_language = "JP",
            prompt_headers = True,
        )

        self.assertEqual(
            result.defaults["locations"]["Zapolyarny Palace, Snezhnaya"],
            "スネージナヤ ザポリャールヌイ宮殿",
        )

    def test_prefix_token_collects_the_following_word_as_context(self) -> None:
        result = quest_format.classify_dialogue(
            pd.DataFrame(
                {"header": ["Paimon"], "text": ["{M#俺}{F#私}なら大丈夫。"]}
            ),
            target_language = "JP",
            prompt_variables = True,
            prompt_headers = False,
        )

        self.assertEqual(
            result.variable_suffix_contexts["{M#俺}{F#私}"],
            "なら大丈夫",
        )

    def test_talk_to_header_uses_the_localized_name(self) -> None:
        cases = (
            (
                "DE",
                "Optionaler Dialog: Sprich mit",
                "Anastasia",
                "Optionaler Dialog: Sprich mit Anastasia",
            ),
            (
                "JP",
                "任意の会話：　と話す",
                "アナスタシヤ",
                "任意の会話：アナスタシヤと話す",
            ),
        )

        for language, template, localized_name, expected in cases:
            result = quest_format.classify_dialogue(
                pd.DataFrame(
                    {
                        "header": ["Optional Dialogue: Talk to Anastasya"],
                        "text": [""],
                    }
                ),
                field_label_map = {"Optional Dialogue: Talk to": template},
                speaker_map = {"Anastasya": localized_name},
                target_language = language,
                prompt_headers = True,
            )

            self.assertEqual(
                result.defaults["optional"][
                    "Optional Dialogue: Talk to Anastasya"
                ],
                expected,
            )

    def test_talk_to_header_keeps_trailing_words(self) -> None:
        result = quest_format.classify_dialogue(
            pd.DataFrame(
                {
                    "header": ["Optional Dialogue: Talk to Anastasya again"],
                    "text": [""],
                }
            ),
            field_label_map = {
                "Optional Dialogue: Talk to": "Optionaler Dialog: Sprich mit"
            },
            speaker_map = {"Anastasya": "Anastasia"},
            target_language = "DE",
            prompt_headers = True,
        )

        self.assertEqual(
            result.defaults["optional"][
                "Optional Dialogue: Talk to Anastasya again"
            ],
            "Optionaler Dialog: Sprich mit Anastasia again",
        )

    def test_korean_talk_to_puts_the_name_before_the_particle(self) -> None:
        result = quest_format.classify_dialogue(
            pd.DataFrame(
                {"header": ["Optional Dialogue: Talk to Anastasya"], "text": [""]}
            ),
            field_label_map = {
                "Optional Dialogue: Talk to": "선택: 와/과 대화하기",
            },
            speaker_map = {"Anastasya": "아나스타샤"},
            target_language = "KR",
            prompt_headers = True,
        )

        self.assertEqual(
            result.defaults["optional"]["Optional Dialogue: Talk to Anastasya"],
            "선택: 아나스타샤와/과 대화하기",
        )

    def test_chinese_talk_to_uses_a_space_slot(self) -> None:
        result = quest_format.classify_dialogue(
            pd.DataFrame(
                {"header": ["Optional Dialogue: Talk to Anastasya"], "text": [""]}
            ),
            field_label_map = {
                "Optional Dialogue: Talk to": "可选对话：与 对话",
            },
            speaker_map = {"Anastasya": "安娜丝塔夏"},
            target_language = "CHS",
            prompt_headers = True,
        )

        self.assertEqual(
            result.defaults["optional"]["Optional Dialogue: Talk to Anastasya"],
            "可选对话：与安娜丝塔夏对话",
        )

    def test_parenthesized_optional_header_uses_the_talk_to_template(self) -> None:
        result = quest_format.classify_dialogue(
            pd.DataFrame(
                {
                    "header": ["(Optional Dialogue: Talk to Anastasya)"],
                    "text": [""],
                }
            ),
            field_label_map = {
                "Optional Dialogue: Talk to": (
                    "Дополнительный диалог: Поговорите с"
                ),
            },
            speaker_map = {"Anastasya": "Анастасия"},
            target_language = "RU",
            prompt_headers = True,
        )

        self.assertEqual(
            result.defaults["optional"][
                "(Optional Dialogue: Talk to Anastasya)"
            ],
            "Дополнительный диалог: Поговорите с Anastasya",
        )

    def test_malformed_condition_headers_are_wrapped(self) -> None:
        cases = (
            "Complete the challenge)",
            "(Complete the challenge",
            "(Complete the challenge)",
        )

        for header in cases:
            result = quest_format.classify_dialogue(
                pd.DataFrame({"header": [header], "text": [""]}),
                prompt_variables = False,
                prompt_headers = False,
            )

            output = quest_format.format_dialogue(result.df, "EN")

            self.assertIn("<em>(Complete the challenge)</em>", output)

    def test_talk_to_header_keeps_the_source_name_for_russian(self) -> None:
        result = quest_format.classify_dialogue(
            pd.DataFrame(
                {"header": ["Optional Dialogue: Talk to Anastasya"], "text": [""]}
            ),
            field_label_map = {
                "Optional Dialogue: Talk to": (
                    "Дополнительный диалог: Поговорите с"
                )
            },
            speaker_map = {"Anastasya": "Анастасия"},
            target_language = "RU",
            prompt_headers = True,
        )

        self.assertEqual(
            result.defaults["optional"]["Optional Dialogue: Talk to Anastasya"],
            "Дополнительный диалог: Поговорите с Anastasya",
        )

    def test_gender_modes_change_the_pair_output(self) -> None:
        cases = (
            ("M/F", "Der Berater/Die Beraterin"),
            ("F/M", "Die Beraterin/Der Berater"),
            ("M", "Der Berater"),
            ("F", "Die Beraterin"),
            ("None", "{F#Die Beraterin}{M#Der Berater}"),
        )

        for mode, expected in cases:
            result = quest_format.classify_dialogue(
                pd.DataFrame(
                    {
                        "header": ["Paimon"],
                        "text": ["{F#Die Beraterin}{M#Der Berater}"],
                    }
                ),
                target_language = "DE",
                gender_mode = mode,
                prompt_variables = False,
                prompt_headers = False,
            )

            output = quest_format.format_dialogue(
                result.df,
                "EN",
                target_language = "DE",
                gender_mode = mode,
            )

            self.assertIn(expected, output)

    def test_gender_mode_preferences(self) -> None:
        for language in ("DE", "RU", "FR", "JP", None):
            self.assertEqual(
                quest_format.gender_mode_for(language),
                "M/F",
            )

        self.assertEqual(quest_format.gender_mode_for("ES"), "M")
        self.assertEqual(quest_format.gender_mode_for("IT"), "M")

    def test_female_first_mode_keeps_full_forms(self) -> None:
        result = quest_format.classify_dialogue(
            pd.DataFrame(
                {
                    "header": ["Paimon"],
                    "text": ["{M#Путешественник}{F#Путешественница}"],
                }
            ),
            target_language = "RU",
            gender_mode = "F/M",
            prompt_variables = False,
            prompt_headers = False,
        )

        output = quest_format.format_dialogue(
            result.df,
            "EN",
            target_language = "RU",
            gender_mode = "F/M",
        )

        self.assertIn("Путешественница/Путешественник", output)

    def test_male_only_mode_drops_the_female_suffix(self) -> None:
        result = quest_format.classify_dialogue(
            pd.DataFrame({"header": ["Paimon"], "text": ["прибыл{F#а}"]}),
            target_language = "RU",
            gender_mode = "M",
            prompt_variables = True,
            prompt_headers = False,
        )

        self.assertEqual(result.defaults["variables"]["{F#а}"], "")

        output = quest_format.format_dialogue(
            result.df,
            "EN",
            target_language = "RU",
            gender_mode = "M",
        )

        self.assertIn("прибыл", output)
        self.assertNotIn("{F#", output)

    def test_female_only_mode_keeps_the_female_suffix(self) -> None:
        result = quest_format.classify_dialogue(
            pd.DataFrame({"header": ["Paimon"], "text": ["прибыл{F#а}"]}),
            target_language = "RU",
            gender_mode = "F",
            prompt_variables = True,
            prompt_headers = False,
        )

        self.assertEqual(result.defaults["variables"]["{F#а}"], "а")

        output = quest_format.format_dialogue(
            result.df,
            "EN",
            target_language = "RU",
            gender_mode = "F",
        )

        self.assertIn("прибыла", output)

    def test_gender_prompts_are_applied_when_unchanged(self) -> None:
        result = quest_format.classify_dialogue(
            pd.DataFrame({"header": ["Paimon"], "text": ["прибыл{F#а}"]}),
            target_language = "RU",
            prompt_variables = True,
            prompt_headers = False,
        )

        quest_format.apply_translations(result.df, {}, result.defaults)

        output = quest_format.format_dialogue(
            result.df,
            "EN",
            target_language = "RU",
        )

        self.assertIn("прибыл/а", output)

    def test_german_multiple_gender_pairs_are_converted(self) -> None:
        result = quest_format.classify_dialogue(
            pd.DataFrame(
                {
                    "header": ["Paimon"],
                    "text": ["{F#A}{M#B}{F#C}{M#D}"],
                }
            ),
            target_language = "DE",
            prompt_variables = True,
            prompt_headers = False,
        )

        self.assertEqual(
            result.defaults["variables"]["{F#A}{M#B}{F#C}{M#D}"],
            "B/A/D/C",
        )

        output = quest_format.format_dialogue(
            result.df,
            "EN",
            target_language = "DE",
        )

        self.assertIn("B/A/D/C", output)

    def test_german_gender_pairs_in_objectives(self) -> None:
        objective_df = pd.DataFrame(
            {
                "header": ["1"],
                "text": ["{F#Die Beraterin}{M#Der Berater}"],
            }
        )

        output = quest_format.format_objective(
            objective_df,
            target_language = "DE",
        )

        self.assertIn("Der Berater/Die Beraterin", output)

    def test_russian_gender_pairs_use_the_shared_base(self) -> None:
        result = quest_format.classify_dialogue(
            pd.DataFrame(
                {
                    "header": ["Paimon"],
                    "text": ["{M#Путешественник}{F#Путешественница}"],
                }
            ),
            target_language = "RU",
            prompt_variables = False,
            prompt_headers = False,
        )

        output = quest_format.format_dialogue(
            result.df,
            "EN",
            target_language = "RU",
        )

        self.assertIn("Путешественник/ца", output)
        self.assertNotIn("{M#", output)
        self.assertNotIn("{F#", output)

    def test_russian_gender_pairs_reverse_order_use_the_shared_base(self) -> None:
        result = quest_format.classify_dialogue(
            pd.DataFrame(
                {
                    "header": ["Paimon"],
                    "text": ["{F#Путешественница}{M#Путешественник}"],
                }
            ),
            target_language = "RU",
            prompt_variables = False,
            prompt_headers = False,
        )

        output = quest_format.format_dialogue(
            result.df,
            "EN",
            target_language = "RU",
        )

        self.assertIn("Путешественник/ца", output)

    def test_russian_gender_pairs_fall_back_without_a_shared_base(self) -> None:
        result = quest_format.classify_dialogue(
            pd.DataFrame(
                {
                    "header": ["Paimon"],
                    "text": [
                        "{M#его}{F#её} и {M#ему}{F#ей}, "
                        "{M#силён}{F#сильна}, {M#него}{F#неё}"
                    ],
                }
            ),
            target_language = "RU",
            prompt_variables = False,
            prompt_headers = False,
        )

        output = quest_format.format_dialogue(
            result.df,
            "EN",
            target_language = "RU",
        )

        self.assertIn("его/её", output)
        self.assertIn("ему/ей", output)
        self.assertIn("силён/сильна", output)
        self.assertIn("него/неё", output)

    def test_russian_short_pronoun_pairs_are_shortened(self) -> None:
        result = quest_format.classify_dialogue(
            pd.DataFrame(
                {"header": ["Paimon"], "text": ["{M#он}{F#она} {M#был}{F#была}"]}
            ),
            target_language = "RU",
            prompt_variables = False,
            prompt_headers = False,
        )

        output = quest_format.format_dialogue(
            result.df,
            "EN",
            target_language = "RU",
        )

        self.assertIn("он/а", output)
        self.assertIn("был/а", output)

    def test_french_gender_pairs_use_the_shared_base(self) -> None:
        result = quest_format.classify_dialogue(
            pd.DataFrame(
                {
                    "header": ["Paimon"],
                    "text": ["{M#acteur}{F#actrice} et {M#un}{F#une}"],
                }
            ),
            target_language = "FR",
            prompt_variables = False,
            prompt_headers = False,
        )

        output = quest_format.format_dialogue(
            result.df,
            "EN",
            target_language = "FR",
        )

        self.assertIn("acteur/rice", output)
        self.assertIn("un/e", output)

    def test_spanish_gender_pairs_use_the_shared_base(self) -> None:
        result = quest_format.classify_dialogue(
            pd.DataFrame(
                {
                    "header": ["Paimon"],
                    "text": ["{M#amigo}{F#amiga} y {M#él}{F#ella}"],
                }
            ),
            target_language = "ES",
            prompt_variables = False,
            prompt_headers = False,
        )

        output = quest_format.format_dialogue(
            result.df,
            "EN",
            target_language = "ES",
            gender_mode = quest_format.GENDER_MODE_MALE_FIRST,
        )

        self.assertIn("amigo/a", output)
        self.assertIn("él/ella", output)

    def test_spanish_gender_defaults_to_male_only(self) -> None:
        result = quest_format.classify_dialogue(
            pd.DataFrame(
                {
                    "header": ["Paimon"],
                    "text": ["{M#amigo}{F#amiga} y {M#él}{F#ella}"],
                }
            ),
            target_language = "ES",
            prompt_variables = False,
            prompt_headers = False,
        )

        output = quest_format.format_dialogue(
            result.df,
            "EN",
            target_language = "ES",
        )

        self.assertIn("amigo", output)
        self.assertIn("él", output)
        self.assertNotIn("amiga", output)
        self.assertNotIn("ella", output)
        self.assertNotIn("amigo/a", output)

    def test_spanish_gender_prefill_defaults_to_male_only(self) -> None:
        token = "{M#amigo}{F#amiga}"
        result = quest_format.classify_dialogue(
            pd.DataFrame({"header": ["Paimon"], "text": [token]}),
            target_language = "ES",
            prompt_variables = True,
            prompt_headers = False,
        )

        self.assertEqual(
            result.defaults["variables"][token],
            "amigo",
        )

    def test_spanish_lone_female_suffix_defaults_to_male(self) -> None:
        result = quest_format.classify_dialogue(
            pd.DataFrame({"header": ["Paimon"], "text": ["asesor{F#a}"]}),
            target_language = "ES",
            prompt_variables = False,
            prompt_headers = False,
        )

        output = quest_format.format_dialogue(
            result.df,
            "EN",
            target_language = "ES",
        )

        self.assertIn("asesor", output)
        self.assertNotIn("asesora", output)
        self.assertNotIn("{F#", output)

    def test_shortened_gender_pairs_in_objectives(self) -> None:
        objective_df = pd.DataFrame(
            {
                "header": ["1"],
                "text": ["{M#Путешественник}{F#Путешественница}"],
            }
        )

        output = quest_format.format_objective(
            objective_df,
            target_language = "RU",
        )

        self.assertIn("Путешественник/ца", output)

    def test_lone_female_suffix_is_merged_into_the_previous_word(self) -> None:
        cases = (
            ("RU", "прибыл{F#а}", "{F#а}", "/а", "прибыл/а"),
            ("FR", "privé{F#e}", "{F#e}", "/e", "privé/e"),
            ("ES", "asesor{F#a}", "{F#a}", "/a", "asesor/a"),
        )

        for language, text, token, default, expected in cases:
            result = quest_format.classify_dialogue(
                pd.DataFrame({"header": ["Paimon"], "text": [text]}),
                target_language = language,
                gender_mode = quest_format.GENDER_MODE_MALE_FIRST,
                prompt_variables = True,
                prompt_headers = False,
            )

            self.assertEqual(
                result.defaults["variables"][token],
                default,
            )

            output = quest_format.format_dialogue(
                result.df,
                "EN",
                target_language = language,
                gender_mode = quest_format.GENDER_MODE_MALE_FIRST,
            )

            self.assertIn(expected, output)
            self.assertNotIn("{F#", output)

    def test_detached_lone_female_token_stays_a_prompt(self) -> None:
        result = quest_format.classify_dialogue(
            pd.DataFrame({"header": ["Paimon"], "text": ["прибыл {F#а}"]}),
            target_language = "RU",
            prompt_variables = True,
            prompt_headers = False,
        )

        self.assertIn("{F#а}", result.prompts["variables"])

        output = quest_format.format_dialogue(
            result.df,
            "EN",
            target_language = "RU",
        )

        self.assertIn("{F#а}", output)

    def test_long_lone_female_token_stays_a_prompt(self) -> None:
        result = quest_format.classify_dialogue(
            pd.DataFrame(
                {"header": ["Paimon"], "text": ["ты он,{F#оставившая}"]}
            ),
            target_language = "RU",
            prompt_variables = True,
            prompt_headers = False,
        )

        self.assertIn("{F#оставившая}", result.prompts["variables"])

    def test_german_lone_female_token_stays_a_prompt(self) -> None:
        result = quest_format.classify_dialogue(
            pd.DataFrame({"header": ["Paimon"], "text": ["Der {F#Beraterin}"]}),
            target_language = "DE",
            prompt_variables = True,
            prompt_headers = False,
        )

        self.assertIn("{F#Beraterin}", result.prompts["variables"])

    def test_prepare_text_handles_non_breaking_spaces_and_ruby(self) -> None:
        self.assertEqual(
            quest_format.prepare_text("A{NON_BREAK_SPACE}B"),
            "A&nbsp;B",
        )

        ruby_output = quest_format.prepare_text("pre{RUBY#[D]ruby text}base")
        self.assertIn('<custom-ruby data-ruby="prebase|ruby text">', ruby_output)

    def test_japanese_ruby_uses_the_surrounding_word_as_the_base(self) -> None:
        cases = (
            ("月の{RUBY#[D]クータル}少女", "少女|クータル"),
            ("「規{RUBY#[D]ルール}」", "規|ルール"),
            ("月神様{RUBY#[D]クーヴァキ}の祝福", "月神様|クーヴァキ"),
            ("月神様の祝{RUBY#[D]クーヴァキ}福", "祝福|クーヴァキ"),
            ("冥界の{RUBY#[D]トゥオネタル}女主人", "女主人|トゥオネタル"),
            ("白い{RUBY#[S]ヴィラモの泉}泉", "泉|ヴィラモの泉"),
            ("ワル{RUBY#[S]黄砂}カ", "ワルカ|黄砂"),
            ("マー{RUBY#[S]小さな}ルパイモン", "マールパイモン|小さな"),
            ("美し{RUBY#[D]シェーンブルン}い泉", "美しい|シェーンブルン"),
        )

        for source, expected in cases:
            output = quest_format.prepare_text(source, "JP")

            self.assertIn(
                '<custom-ruby data-ruby="%s"></custom-ruby>' % expected,
                output,
            )
            self.assertNotIn("{RUBY#", output)

    def test_ruby_tag_after_a_word_uses_that_word_as_the_base(self) -> None:
        cases = (
            ("Дева{RUBY#[D]Куутар} Луны", "Дева|Куутар"),
            ("Белый{RUBY#[D]Велламо} источник", "Белый|Велламо"),
            ("хозяйка{RUBY#[D]Туонетар} мира", "хозяйка|Туонетар"),
        )

        for source, expected in cases:
            output = quest_format.prepare_text(source, "RU")

            self.assertIn(
                '<custom-ruby data-ruby="%s"></custom-ruby>' % expected,
                output,
            )
            self.assertNotIn("{RUBY#", output)

        spaced = quest_format.prepare_text(
            "привела Дева{RUBY#[D]Куутар} Луны",
            "RU",
        )

        self.assertIn("привела<custom-ruby", spaced)
        self.assertIn("</custom-ruby>Луны", spaced)
        self.assertEqual(
            quest_format.prepare_text(
                "И раз хозяйка{RUBY#[D]Туонетар} мира мёртвых",
                "RU",
            ),
            'И раз<custom-ruby data-ruby="хозяйка|Туонетар">'
            "</custom-ruby>мира мёртвых",
        )

    def test_prepare_text_converts_literal_newlines_to_breaks(self) -> None:
        self.assertEqual(
            quest_format.prepare_text(r"Line one\nLine two"),
            "Line one<br>Line two",
        )
        self.assertEqual(
            quest_format.prepare_text(r"Line one\r\nLine two"),
            "Line one<br>Line two",
        )

    def test_color_tags_are_converted_to_html_spans(self) -> None:
        self.assertEqual(
            quest_format.prepare_text("<color=#00E1FFFF>Keys</color>"),
            '<span style="color: rgb(0, 225, 255);">Keys</span>',
        )
        self.assertIn(
            "rgb(255, 0, 0)",
            quest_format.prepare_text("<color=#FF0000>Red</color>"),
        )
        self.assertIn(
            "rgba(255, 0, 0, 0.502)",
            quest_format.prepare_text("<color=#FF000080>Half</color>"),
        )

    def test_color_tags_survive_dialogue_and_objective_formatting(self) -> None:
        result = quest_format.classify_dialogue(
            pd.DataFrame(
                {
                    "header": ["Paimon"],
                    "text": ["<color=#00E1FFFF>Keys</color>"],
                }
            ),
            prompt_variables = False,
            prompt_headers = False,
        )

        dialogue_output = quest_format.format_dialogue(result.df, "EN")
        self.assertIn(
            '<span style="color: rgb(0, 225, 255);">Keys</span>',
            dialogue_output,
        )
        self.assertNotIn("<color=", dialogue_output)

        objective_output = quest_format.format_objective(
            pd.DataFrame(
                {
                    "header": ["1"],
                    "text": ["<color=#00E1FFFF>Keys</color>"],
                }
            )
        )
        self.assertIn(
            '<span style="color: rgb(0, 225, 255);">Keys</span>',
            objective_output,
        )

    def test_text_after_colored_spans_keeps_base_color(self) -> None:
        result = quest_format.classify_dialogue(
            pd.DataFrame(
                {
                    "header": ["", "", "Paimon"],
                    "text": [
                        "Obtain the <color=#00E1FFFF>Keys</color> and go",
                        "<color=#00E1FFFF>Keys</color> and go",
                        "Obtain the <color=#00E1FFFF>Keys</color> and go",
                    ],
                }
            ),
            prompt_variables = False,
            prompt_headers = False,
        )

        english_output = quest_format.format_dialogue(result.df, "EN")
        russian_output = quest_format.format_dialogue(result.df, "RU")

        for output in (english_output, russian_output):
            # Action rows keep the explicit white base color after a color.
            self.assertIn(
                '</span><span style="color: rgb(255, 255, 255);"> and go</span>',
                output,
            )
            # The base color must not wrap the colored span itself.
            self.assertNotIn(
                'color: rgb(255, 255, 255);">Obtain the '
                '<span style="color: rgb(0, 225, 255)',
                output,
            )
            # Dialogue body text keeps the editor default color.
            self.assertIn(
                '<span style="color: rgb(0, 225, 255);">Keys</span> and go</p>',
                output,
            )

    def test_color_tags_and_german_gender_pairs_compose(self) -> None:
        output = quest_format.prepare_text(
            "<color=#00E1FFFF>{F#Die Beraterin}{M#Der Berater}</color>",
            "DE",
        )

        self.assertIn("Der Berater/Die Beraterin", output)
        self.assertIn("rgb(0, 225, 255)", output)


if __name__ == "__main__":
    unittest.main()
