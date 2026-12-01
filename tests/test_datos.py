import pandas as pd
import pytest

from src.datos import limpiar, variables


def eventos(**cambios):
    base = {"id_evento": ["E1", "E2"], "fecha_hora": pd.to_datetime(["2026-01-01 23:00", "2026-01-03 10:00"]),
            "provincia": ["Madrid", "Valencia"], "tipo_evento": ["intrusion", "sabotaje"],
            "dispositivo": ["camara", "panel"], "tiempo_resp_s": [40, 55], "falsa_alarma": [True, False]}
    base.update(cambios)
    return pd.DataFrame(base)


def test_quita_duplicados():
    df = eventos(id_evento=["E1", "E1"])
    assert len(limpiar(df)) == 1


def test_quita_tiempos_imposibles():
    df = eventos(tiempo_resp_s=[-5, 55])
    assert limpiar(df)["tiempo_resp_s"].min() > 0


def test_falla_si_falta_columna():
    with pytest.raises(ValueError):
        limpiar(eventos().drop(columns=["provincia"]))


def test_variables_noche_y_fin_de_semana():
    X, y = variables(eventos())
    assert X.loc[0, "noche"] == 1 and X.loc[1, "noche"] == 0
    assert X.loc[1, "fin_de_semana"] == 1  # 3 de enero de 2026 es sábado
    assert list(y) == [1, 0]


def test_quita_nulos_en_columnas_clave():
    df = eventos(tipo_evento=["intrusion", None])
    assert len(limpiar(df)) == 1


def test_quita_tiempos_mayores_de_una_hora():
    df = eventos(tiempo_resp_s=[40, 4000])
    assert len(limpiar(df)) == 1
