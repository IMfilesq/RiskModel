Pakiet z modelem ryzyka rynkowego (łączącego GARCH, ogony EVT, kopuły oraz symulacje Monte Carlo). Służy do dopasowywania modelu, wyznaczania prognozowanych miar ryzyka (VaR i ES) oraz przeprowadzania testów wstecznych inspirowanych standardem FRTB na dziennych notowaniach rynkowych. Konfiguracja uruchamiania opiera się na Hydrze i OmegaConf. Szczegóły matematyczne i metodologia znajdują się w `report.pdf`.

Autorzy: **Igor Misterowicz**, **Filip Michewicz**
Opieka naukowa: **dr Kamil Bogus**

### Spis treści

- [Instalacja i środowisko](#instalacja-i-środowisko)
- [Najważniejsze biblioteki i funkcje](#najważniejsze-biblioteki-i-funkcje)
- [Konfiguracja](#konfiguracja)
- [Przygotowanie danych](#przygotowanie-danych)
- [Uruchamianie](#uruchamianie)
- [Dostęp do wyników](#dostęp-do-wyników)
- [Struktura obiektów wynikowych](#struktura-obiektów-wynikowych)

### Instalacja i środowisko

1. Należy zainstalować menedżer pakietów i środowisk **uv**:

   ```bash
   pip install uv
   ```

2. Następnie należy zsynchronizować środowisko i zależności projektu:

   ```bash
   uv sync
   ```

### Najważniejsze biblioteki i funkcje

Kluczowe biblioteki: `hydra`, `matplotlib`, `pandas`, `scipy`, `arch`, `pyvinecopulib`, `statsmodels`.

| Zastosowanie | Funkcja / klasa | Biblioteka |
|---|---|---|
| Test ADF | `adfuller` | `statsmodels.tsa.stattools` |
| Test KPSS | `kpss` | `statsmodels.tsa.stattools` |
| Test Phillipsa–Perrona | `PhillipsPerron` | `arch.unitroot` |
| Test Ljunga–Boxa | `acorr_ljungbox` | `statsmodels.stats.diagnostic` |
| Test Engle'a (ARCH) | `het_arch` | `statsmodels.stats.diagnostic` |
| Test Jarque–Bera | `jarque_bera` | `statsmodels.stats.stattools` |
| Test Shapiro–Wilka | `shapiro` | `scipy.stats` |
| Test dwumianowy VaR | `binomtest` | `scipy.stats` |
| Model GARCH | `arch_model(...).fit()` | `arch` |
| Ogony (GPD) | `genpareto` | `scipy.stats` |
| Kopuły | `Vinecop.from_data`, `FitControlsVinecop` | `pyvinecopulib` |

### Konfiguracja

Plikiem konfiguracyjnym jest `src/riskmodel/config.py`. Można w nim zmienić wartości domyślne lub nadpisywać je w locie z poziomu terminala (składnia Hydra):

```bash
uv run backtest plot.create=False simulation.horizon=10
```

Powyższy przykład wyłącza generowanie wykresów oraz ustawia horyzont prognozy na 10 dni. Przed uruchomieniem należy zwrócić szczególną uwagę na:

- tickery interesujących aktywów (`data.oth_tickers`, `data.crypto_tickers`),
- zakres dat (`data.start_date`),
- źródło danych (`data.use_stooq`) oraz ścieżkę pliku (`data.file_path`).

### Przygotowanie danych

Skrypty uruchamiające (`riskmodel` oraz `backtest`) próbują pobrać brakujące notowania przed startem obliczeń, w zależności od ustawienia `data.use_stooq`:

- **Stooq (`data.use_stooq=True`)** — należy utworzyć katalog `data/stooq_data/` i umieścić w nim dzienne notowania pobrane z [stooq.pl](https://stooq.pl/) z domyślną nazwą pliku.
- **Tiingo (`data.use_stooq=False`)** — należy dodać klucz w pliku `.env` w głównym katalogu projektu (`TIINGO_API_KEY=...`) i ustawić `data.use_stooq=False` (w `src/riskmodel/config.py` lub w komendzie). Dane pobierają się automatycznie do `data.file_path`, jeśli plik jeszcze nie istnieje. Po zmianie tickerów lub zakresu dat należy usunąć stary plik CSV, aby pobrać go ponownie. Przykład:

  ```bash
  uv run riskmodel data.use_stooq=False simulation.horizon=10 data.window_size=1000
  ```

### Uruchamianie

#### Dopasowanie modelu i prognoza miar ryzyka

Polecenie dopasowuje model na ostatnich `data.window_size` dniach dostępnych danych, wykonuje analizę statystyczną i diagnostykę oraz zwraca miary ryzyka na zadany horyzont:

```bash
uv run riskmodel simulation.horizon=10 data.window_size=1000
```

#### Testy wsteczne (backtest)

Polecenie przeprowadza testy wsteczne (np. dla 1-dniowych miar ryzyka), rekalibrując model na kroczącym oknie:

```bash
uv run backtest plot.create=False simulation.horizon=1 data.window_size=1000
```

> **Uwaga:** Pełne testy wsteczne z rekalibracją modelu mogą zająć kilka godzin.

### Dostęp do wyników

Wyniki są wypisywane w terminalu oraz zapisywane w katalogu wyjściowym zarządzanym przez **Hydrę** (`outputs/RRRR-MM-DD/GG-MM-SS/`), tworzonym automatycznie:

- `model_result.pkl` — wynik uruchomienia `riskmodel`,
- `backtest_result.pkl` — wynik uruchomienia `backtest`.

Przykładowy odczyt zapisanego obiektu w Pythonie:

```python
import pickle
from pathlib import Path

from riskmodel.schemas import BacktestResult, ModelResult

pickle_path = Path("outputs/2026-12-18/16-51-44/backtest_result.pkl")
with pickle_path.open("rb") as f:
    backtest_result: BacktestResult = pickle.load(f)
```

Wynik głównego modelu wczytuje się analogicznie z pliku `model_result.pkl` do typu `ModelResult`.

### Struktura obiektów wynikowych

Wszystkie schematy wyników są zdefiniowane jako `@dataclass` w `riskmodel.schemas`. Poniżej znajduje się opis głównych obiektów.

#### `ModelResult` (`model_result.pkl`)

Główny obiekt zwracany przez `riskmodel`:

| Pole | Typ | Opis |
| :--- | :--- | :--- |
| `scaling_factors` | `dict[str, float]` | Automatycznie dobrane przez GARCH współczynniki skalujące dla poszczególnych aktywów. |
| `fig` | `FigResult \| None` | Wygenerowane wykresy (lub `None`, jeśli wyłączono tworzenie wykresów). |
| `risk_measures` | `RiskMeasures` | Prognozowane miary ryzyka (`var`, `es`, `es_quantile`, `es_level`, `var_level`). |
| `garch` | `GarchResult` | Wyniki dopasowania modeli GARCH (`pvals`, `coefs`). |
| `dist` | `DistResult` | Parametry dopasowanego rozkładu reszt (`params`). |
| `copula` | `CopulaResult` | Struktura drzewa i parametry dopasowanej kopuły R-vine. |
| `test` | `TestResult` | Wyniki testów statystycznych przed i po korekcie zmienności. |

#### `BacktestResult` (`backtest_result.pkl`)

Główny obiekt zwracany przez `backtest`:

| Pole | Typ | Opis |
| :--- | :--- | :--- |
| `back_data` | `BackRunResult` | Szeregi z przebiegu backtestu (`var`, `es`, `es_quantile`, `actual`). |
| `back_metrics_result` | `BackMetrics` | Metryki empiryczne i testy przekroczeń (`var_violations`, `rolling_violations`, `emp_es`, `var_pvals`). |
| `frtb_plots` | `FrtbPlots \| None` | Wykresy diagnostyczne FRTB dla poziomów `0.99` i `0.975` (lub `None`). |
