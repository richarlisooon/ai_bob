
CITY_ALIASES: dict[str, str] = {
    "мск":                  "Moscow",

    "спб":                  "Saint Petersburg",
    "спбг":                 "Saint Petersburg",
    "питер":                "Saint Petersburg",
    "петербург":            "Saint Petersburg",

    "нижний":               "Nizhny Novgorod",
    "нижний новгород":      "Nizhny Novgorod",
    "нн":                   "Nizhny Novgorod",

    "екб":                  "Yekaterinburg",
    "екат":                 "Yekaterinburg",
    "ёбург":                "Yekaterinburg",
    "ебург":                "Yekaterinburg",

    "новосиб":              "Novosibirsk",
    "нск":                  "Novosibirsk",

    "челяба":               "Chelyabinsk",
    "чел":                  "Chelyabinsk",

    "владик":               "Vladivostok",

    "хаб":                  "Khabarovsk",

    "вронж":                "Voronezh",

    "ростов":               "Rostov-on-Don",
    "рнд":                  "Rostov-on-Don",

    "новгород":             "Veliky Novgorod",

    "махач":                "Makhachkala",

    "ленинград":            "Saint Petersburg",
    "петроград":            "Saint Petersburg",
    "свердловск":           "Yekaterinburg",
    "горький":              "Nizhny Novgorod",
    "куйбышев":             "Samara",
    "сталинград":           "Volgograd",
    "царицын":              "Volgograd",
    "симбирск":             "Ulyanovsk",
}


def resolve_alias(city: str) -> str:

    return CITY_ALIASES.get(city.lower().strip(), city)