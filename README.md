# Entente-Cordiale-v2
# Data analysis for the Entente Cordiale Challenge. 

Data sources:
- ship positions: Åbo Akademi AIS dataset, [doi:10.5281/zenodo.8112336](https://doi.org/10.5281/zenodo.8112336) (CC BY 4.0)
- Samus Swan test data: [Danish Maritime Authority](http://aisdata.ais.dk)
- cable routes: EMODnet Human Activities, Estonian Land Board, and © OpenStreetMap contributors (ODbL) for bornholm
- This analysis covers four routes in the gulf of finland (estlink 1 + 2, balticconnector, one elisa fibre cable) in july 2022 and december 2021.


## To run:

run everything from the main folder:

```bash
pip install -r requirements.txt
python scripts/05_set_alarm_thresholds_and_test_them.py
```

Note: scripts 04 and 10 need the raw ship data, which is about 1.6 GB so it's not in here (too large for Github), so to get it:

```bash
python scripts/01_download_ais_month.py 2022-07
python scripts/01_download_ais_month.py 2021-12
```



## Limitations and notes:

- the gulf of finland routes are rough planning lines, and the port positions in script 10 are approximate
- there's only one real incident with a track, so the detection rates are all simulated
- script 11 uses just 3 real incidents (whole gulf, not only our four routes) and the after-a-break numbers rest on assumptions, listed in the script
- it's only two months, neither with heavy ice, and from before most of the shadow fleet traffic
