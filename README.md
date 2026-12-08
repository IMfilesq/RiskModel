# instalacja menadżera pakietów i środowiska
pip install uv
# sychronizacja
uv sync
# dodanie kucza api do pobierania danych
zaloguj się na https://www.tiingo.com/ zakładka account, token
utwórz w folderze głownym projektu plik .env wpisz w nim TIINGO_API_KEY=TwójToken


# kompilacja raportu wymaga zainstalowanego quarto oraz tinytex (quarto install tinytex)
QUARTO_PYTHON="$(uv run which python)" quarto render report/report.qmd --to pdf
# kompilacja prezentacji
QUARTO_PYTHON="$(uv run which python)" quarto render report/result_slideshow.qmd --to beamer

# Odpalenia backtestu frtb
uv run backtest plot.create=False simulation.horizon=1
# Odpalenia backtestu 10d
uv run backtest plot.create=False simulation.horizon=10
# Odpalenie modelu na 1000 ostatnich dni, zwraca wszystkie wykresy i p-wartości testów
uv run riskmodel
