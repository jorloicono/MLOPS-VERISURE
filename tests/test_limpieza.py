import pandas as pd

def test_limpiar_quitar_nulos_y_duplicados():
    df = pd.Dataframe({"a": [1, 1, None], "a": [1,1, None]})


