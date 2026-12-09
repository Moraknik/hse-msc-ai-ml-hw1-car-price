"""Предобработка сырых данных об автомобилях.

Функции совпадают с теми, что используются в ноутбуке при обучении модели,
чтобы в приложении данные обрабатывались точно так же.
"""
import re

import numpy as np
import pandas as pd

KGM_TO_NM = 9.80665


def to_number(value):
    """'23.4 kmpl' -> 23.4, '1248 CC' -> 1248.0, ' bhp' -> NaN."""
    if pd.isna(value):
        return np.nan
    found = re.search(r"\d+(?:\.\d+)?", str(value))
    number = float(found.group()) if found else np.nan
    return number if number > 0 else np.nan      # нулевая мощность или расход: это не значение, а пропуск


def parse_torque(value):
    """Строка torque -> (момент в Нм, обороты максимального момента).

    Форматы в данных: '190Nm@ 2000rpm', '250Nm@ 1500-2500rpm', '12.7@ 2,700(kgm@ rpm)',
    '22.4 kgm at 1750-2750rpm', '380Nm(38.7kgm)@ 2500rpm', '400Nm@ 2000+/-500rpm', '210 / 1900'.
    kgm переводим в Нм (1 кгс*м = 9.80665 Нм); для диапазона оборотов берём верхнюю границу.
    """
    if pd.isna(value):
        return np.nan, np.nan
    s = str(value).lower().replace(",", "")
    s = re.sub(r"\+/-\s*\d+", "", s)                       # '+/-500' не является оборотами
    numbers = [float(x) for x in re.findall(r"\d+(?:\.\d+)?", s)]
    if not numbers:
        return np.nan, np.nan
    torque = numbers[0]
    # Переводим в Нм, только если единицы не Нм И число похоже на kgm (меньше 50).
    # В данных есть строки вида '115@ 2,500(kgm@ rpm)': подписано kgm, но 115 kgm = 1128 Нм для Tata Sumo
    # невозможны, это Нм с неверной подписью.
    if "nm" not in s and torque < 50:
        torque *= KGM_TO_NM
    parts = re.split(r"@|at|/", s, maxsplit=1)
    rpm = np.nan
    if len(parts) > 1:
        rpm_numbers = [float(x) for x in re.findall(r"\d+(?:\.\d+)?", parts[1])]
        if rpm_numbers:
            rpm = max(rpm_numbers)
            if rpm > 10000:                                  # опечатка вида '21,800': считаем пропуском
                rpm = np.nan
    return torque, rpm


def clean_raw(df):
    """Приводит сырые столбцы к числам. Работает и для train, и для test, и для данных в приложении."""
    df = df.copy()
    for col in ["mileage", "engine", "max_power"]:
        df[col] = df[col].map(to_number).astype(float)
    parsed = df["torque"].map(parse_torque)
    df["torque"] = parsed.map(lambda t: t[0]).astype(float)
    df["max_torque_rpm"] = parsed.map(lambda t: t[1]).astype(float)
    return df


def add_features(df, was_missing):
    """Новые признаки из уже очищенных столбцов. Та же функция используется в Streamlit-приложении."""
    out = df.copy()
    words = out["name"].str.split()
    out["brand"] = words.str[0]
    out["model"] = words.str[:2].str.join(" ")                   # марка + модель, например 'Maruti Swift'
    out["age"] = 2021 - out["year"]                              # данные собраны до 2020 года включительно
    out["age_sq"] = out["age"] ** 2                              # зависимость цены от года нелинейна
    out["log_km"] = np.log1p(out["km_driven"])
    out["log_power"] = np.log1p(out["max_power"])
    out["log_engine"] = np.log1p(out["engine"])
    out["log_torque"] = np.log1p(out["torque"])
    out["power_per_litre"] = out["max_power"] / out["engine"] * 1000   # "лошадей" на литр объёма
    out["owner_3plus"] = out["owner"].isin(["Third Owner", "Fourth & Above Owner"]).astype(int)
    out["first_owner_dealer"] = ((out["owner"] == "First Owner") & (out["seller_type"] != "Individual")).astype(int)
    out["was_missing"] = np.asarray(was_missing).astype(int)     # тех. характеристики были пропущены и заполнены медианой
    out["seats"] = out["seats"].astype(str)
    return out.drop(columns=["name"])


REQUIRED_COLUMNS = ["name", "year", "km_driven", "fuel", "seller_type", "transmission", "owner"]
OPTIONAL_COLUMNS = ["mileage", "engine", "max_power", "torque", "seats"]   # пропуски заполняются медианами train


def prepare_features(raw, artifact):
    """Сырые данные (как в исходном csv) -> признаки для модели.

    Возвращает (features, notes): notes это список сообщений о том, что было исправлено или заполнено.
    Бросает ValueError с понятным текстом, если данные нельзя обработать.
    """
    notes = []
    df = raw.copy()
    df.columns = [str(c).strip() for c in df.columns]

    missing_required = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing_required:
        raise ValueError("В данных нет обязательных столбцов: " + ", ".join(missing_required))
    for col in OPTIONAL_COLUMNS:
        if col not in df.columns:
            df[col] = np.nan
            notes.append(f"Столбца '{col}' нет: значения заполнены медианой обучающей выборки.")
    if len(df) == 0:
        raise ValueError("В данных нет ни одной строки.")

    for col in ["year", "km_driven", "seats"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    bad_rows = df[["year", "km_driven"]].isna().any(axis=1) | df["name"].isna()
    if bad_rows.any():
        raise ValueError(
            "В строках " + ", ".join(str(i + 1) for i in np.flatnonzero(bad_rows.values)[:10])
            + " не заполнены или не являются числами year / km_driven, либо пустое name."
        )
    for col in ["name", "fuel", "seller_type", "transmission", "owner"]:
        df[col] = df[col].astype(str).str.strip()

    df = clean_raw(df)
    fill_cols = artifact["fill_cols"]
    was_missing = df[fill_cols].isna().any(axis=1)
    if was_missing.any():
        notes.append(f"Строк с пропусками в технических характеристиках: {int(was_missing.sum())}. "
                     "Пропуски заполнены медианами обучающей выборки.")
    df[fill_cols] = df[fill_cols].fillna(pd.Series(artifact["medians"]))
    df["engine"] = df["engine"].round().astype(int)
    df["seats"] = df["seats"].round().astype(int)

    known = artifact.get("known_categories", {})
    for col, values in known.items():
        unknown = sorted(set(df[col]) - set(values))
        if unknown:
            notes.append(f"Неизвестные значения в '{col}': {', '.join(unknown[:5])}. "
                         "Модель не видела их при обучении, прогноз для таких строк менее надёжен.")

    features = add_features(df[REQUIRED_COLUMNS + ["mileage", "engine", "max_power", "torque", "max_torque_rpm", "seats"]],
                            was_missing)
    return features, notes
