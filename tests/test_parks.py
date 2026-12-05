from pitchwx.parks import load_dev_parks, load_parks, park_for


def test_one_park_per_team_season():
    parks = load_parks()
    for team in parks["home_team"].unique():
        for season in range(2015, 2027):
            hits = parks[(parks["home_team"] == team)
                         & (parks["first_season"] <= season)
                         & (parks["last_season"] >= season)]
            assert len(hits) <= 1, (team, season)


def test_lookup():
    assert park_for("OAK", 2023)["station"] == "OAK"
    assert park_for("TB", 2025)["roof"] == "open"


def test_dev_parks_keep_outside_air():
    for _, row in load_dev_parks().iterrows():
        season = int(str(row["seasons"]).split("-")[0])
        assert park_for(row["home_team"], season)["roof"] in {"open", "umbrella"}, row["park"]


def test_athletics_label_in_oakland_years():
    assert park_for("ATH", 2023)["park"] == "Oakland Coliseum"
    assert park_for("ATH", 2025)["park"] == "Sutter Health Park"
