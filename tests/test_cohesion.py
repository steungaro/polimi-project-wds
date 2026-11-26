"""Tests of parliament/analysis/cohesion.py on small hand-made tables.

Run from the repository root: python -m pytest tests -v
"""

import pandas as pd

from parliament.analysis import cohesion as c

GOVERNMENTS = {"g82", "g102", "g122", "g142", "g162", "g182", "g202"}


def test_government_initiative():
    initiative = pd.Series(["Governo", "Gov. Meloni-I: Ministro affari esteri Tajani ed altri",
                            "Pres. Consiglio Renzi Matteo (Renzi-I)", "Parlamentare", "Sen.  Barani Lucio", None])
    assert c.is_government_initiative(initiative).tolist() == [True, True, True, False, False, False]


def test_agenda_flags_any_government_bill():
    links = pd.DataFrame({"house": ["chamber", "chamber", "chamber"], "rollcall_id": ["r1", "r1", "r2"],
                          "bill_id": ["b_gov", "b_parl", "b_parl"]})
    bills = pd.DataFrame({"house": ["chamber", "chamber"], "bill_id": ["b_gov", "b_parl"],
                          "initiative": ["Governo", "Parlamentare"]})
    flags = c.agenda_flags(links, bills)
    assert flags.loc[("chamber", "r1")] and not flags.loc[("chamber", "r2")]


def confidence_table(rows):
    """rows: (house, date, family, supports, government_id)."""
    df = pd.DataFrame(rows, columns=["house", "date", "family", "supports", "government_id"])
    df["date"] = pd.to_datetime(df["date"])
    return df


def test_majority_uses_same_government():
    conf = confidence_table([("chamber", "2021-01-19", "pd", True, "g162"),
                             ("chamber", "2021-02-18", "pd", True, "g182")])
    positions = pd.DataFrame({"house": ["chamber"] * 3, "family": ["pd"] * 3,
                              "date": pd.to_datetime(["2021-01-20", "2021-02-15", "2021-02-20"]),
                              "government_id": ["g162", "g182", "g182"]})
    # 15 Feb: Draghi in office, before its first confidence vote: no majority yet
    assert c.majority_flags(positions, conf).tolist() == [True, False, True]


def test_rollcall_measures():
    positions = pd.DataFrame({
        "house": ["chamber"] * 3, "leg": [18] * 3, "rollcall_id": ["r1"] * 3,
        "date": pd.to_datetime(["2020-03-01"] * 3), "government_id": ["g162"] * 3,
        "family": ["pd", "m5s", "lega"], "position": ["yes", "no", "no"],
        "voters": [100, 50, 80], "cohesion": [0.9, 1.0, 1.0], "in_majority": [True, True, False]})
    rollcalls = pd.DataFrame({"house": ["chamber"], "rollcall_id": ["r1"], "yes": [95], "no": [60],
                              "abstain": [5], "approved": [True]})
    agenda = pd.Series([True], index=pd.MultiIndex.from_tuples([("chamber", "r1")]))
    m = c.rollcall_measures(positions, rollcalls, agenda).iloc[0]
    assert m["line"] == "yes" and m["split"] and m["agenda"]
    assert m["n_majority"] == 2
    assert abs(m["dissent_votes"] - 10) < 1e-9 and m["majority_voters"] == 150
    assert not m["defeated"]
    assert abs(m["margin"] - (95 - 65) / 160) < 1e-9
    lost = c.rollcall_measures(positions, rollcalls.assign(approved=False), agenda).iloc[0]
    assert lost["defeated"]


def test_abstaining_majority_is_not_defeated():
    positions = pd.DataFrame({
        "house": ["senate"], "leg": [18], "rollcall_id": ["r1"], "date": pd.to_datetime(["2020-05-13"]),
        "government_id": ["g162"], "family": ["pd"], "position": ["abstain"], "voters": [30],
        "cohesion": [1.0], "in_majority": [True]})
    rollcalls = pd.DataFrame({"house": ["senate"], "rollcall_id": ["r1"], "yes": [105], "no": [1],
                              "abstain": [130], "approved": [True]})
    assert not c.rollcall_measures(positions, rollcalls, pd.Series(dtype=bool)).iloc[0]["defeated"]


def test_rollcall_measures_drops_rollcalls_without_majority():
    positions = pd.DataFrame({
        "house": ["chamber"], "leg": [17], "rollcall_id": ["r1"], "date": pd.to_datetime(["2013-04-10"]),
        "government_id": ["g62"], "family": ["pd"], "position": ["yes"], "voters": [100],
        "cohesion": [1.0], "in_majority": [False]})
    rollcalls = pd.DataFrame({"house": ["chamber"], "rollcall_id": ["r1"], "yes": [100], "no": [0],
                              "abstain": [0], "approved": [True]})
    assert c.rollcall_measures(positions, rollcalls, pd.Series(dtype=bool)).empty


def test_margin_with_missing_abstain_total():
    positions = pd.DataFrame({
        "house": ["senate"] * 2, "leg": [18] * 2, "rollcall_id": ["r1"] * 2, "date": pd.to_datetime(["2020-03-01"] * 2),
        "government_id": ["g162"] * 2, "family": ["pd", "lega"], "position": ["yes", "no"], "voters": [30, 60],
        "cohesion": [1.0, 1.0], "in_majority": [True, False]})
    rollcalls = pd.DataFrame({"house": ["senate"], "rollcall_id": ["r1"], "yes": [150], "no": [100],
                              "abstain": [None], "approved": [True]})
    m = c.rollcall_measures(positions, rollcalls, pd.Series(dtype=bool)).iloc[0]
    assert abs(m["margin"] - 50 / 250) < 1e-9


def measures_table(rows):
    """rows: (date, government_id, agenda, split, defeated, margin), one roll call each."""
    df = pd.DataFrame(rows, columns=["date", "government_id", "agenda", "split", "defeated", "margin"])
    df["date"] = pd.to_datetime(df["date"])
    return df.assign(house="chamber", leg=18, rollcall_id=[f"r{i}" for i in range(len(df))],
                     n_majority=2, line="yes", dissent_votes=1.0, majority_voters=100.0)


EMPTY_CONFIDENCE = pd.DataFrame(columns=["house", "rollcall_id", "date", "family", "yes", "no", "abstain",
                                         "supports", "government_id", "members"])


def test_monthly_min_rollcalls():
    rows = [("2020-03-02", "g162", True, False, False, 0.5)] * 9 + [("2020-03-03", "g162", False, False, True, 0.5)] * 3
    m = c.monthly_signals(measures_table(rows), EMPTY_CONFIDENCE).iloc[0]
    assert m["n_agenda"] == 9 and m["n_all"] == 12
    assert pd.isna(m["split"]) and pd.isna(m["dissent"]) and pd.isna(m["thin_margin"])
    assert m["defeats"] == 3 / 12


def test_monthly_signal_values():
    rows = [("2020-03-02", "g162", True, i < 2, False, 0.2 + 0.01 * i) for i in range(10)]
    m = c.monthly_signals(measures_table(rows), EMPTY_CONFIDENCE).iloc[0]
    assert m["split"] == 0.2
    assert abs(m["dissent"] - 0.01) < 1e-9
    assert abs(m["thin_margin"] - (1 - 0.245)) < 1e-9


def test_month_split_between_governments():
    rows = ([("2021-02-05", "g162", True, False, False, 0.5)] * 10
            + [("2021-02-20", "g182", True, False, False, 0.5)] * 10)
    m = c.monthly_signals(measures_table(rows), EMPTY_CONFIDENCE)
    assert sorted(m["government_id"]) == ["g162", "g182"]
    assert (m["month"] == pd.Timestamp("2021-02-01")).all()


def confidence_votes():
    rows = [  # house, rollcall_id, date, family, yes, no, abstain, supports, government_id, members
        ("chamber", "c1", "2020-01-10", "x", 10, 0, 0, True, "g162", 10),
        ("chamber", "c1", "2020-01-10", "y", 5, 0, 0, True, "g162", 5),
        ("chamber", "c2", "2020-02-10", "x", 0, 10, 0, False, "g162", 10),
        ("chamber", "c2", "2020-02-10", "y", 5, 0, 0, True, "g162", 5),
        ("chamber", "c3", "2020-03-10", "x", 10, 0, 0, True, "g162", 10),
        ("chamber", "c3", "2020-03-10", "y", 5, 0, 0, True, "g162", 5),
    ]
    df = pd.DataFrame(rows, columns=EMPTY_CONFIDENCE.columns)
    df["date"] = pd.to_datetime(df["date"])
    return df


def test_conf_defections_previous_vote():
    rows = [(f"2020-0{month}-15", "g162", True, False, False, 0.5) for month in (1, 2, 3) for _ in range(10)]
    m = c.monthly_signals(measures_table(rows), confidence_votes()).set_index("month")["conf_defections"]
    assert pd.isna(m[pd.Timestamp("2020-01-01")])  # first confidence vote of the government: skipped
    assert abs(m[pd.Timestamp("2020-02-01")] - 10 / 15) < 1e-9
    assert m[pd.Timestamp("2020-03-01")] == 0  # x had stopped supporting: only y counts


def thermometer_input(values, signal="split"):
    months = pd.date_range("2020-01-01", periods=len(values), freq="MS")
    df = pd.DataFrame({"house": "chamber", "government_id": "g1", "month": months})
    for s in c.SIGNALS:
        df[s] = values if s == signal else 0.0
    return df


def test_scores_compare_with_previous_months():
    out = c.add_scores(thermometer_input([0, 0, 0, 0, 10.0]))
    assert out["score_split"].iloc[:3].isna().all()
    assert out["score_split"].iloc[3] == 0
    assert out["score_split"].iloc[4] > 0
    changed = c.add_scores(thermometer_input([0, 0, 0, 0, 99.0]))
    assert changed["score_split"].iloc[3] == out["score_split"].iloc[3]


def test_alarm_count():
    df = thermometer_input([0, 0.01, 0, 0.01, 10.0, 0])  # split spikes in month 5
    df["dissent"] = [0, 0.01, 0, 0.01, 0, 10.0]  # dissent and thin margin spike in month 6
    df["thin_margin"] = [0, 0.01, 0, 0.01, 0, 10.0]
    out = c.add_scores(df)
    assert out["n_alarms"].tolist()[3:] == [0, 1, 2]
    assert out["n_alarms"].isna().tolist() == [True] * 3 + [False] * 3


def memberships_of(house, sizes, start="2015-01-01"):
    """One membership per member: sizes = {group_id: number of members}."""
    rows = [(house, 17, f"{g}_{i}", g, pd.Timestamp(start), pd.NaT) for g, n in sizes.items() for i in range(n)]
    return pd.DataFrame(rows, columns=["house", "leg", "member_id", "group_id", "start", "end"])


def test_scattered_absences_are_not_defections():
    conf = confidence_votes()
    conf.loc[(conf["rollcall_id"] == "c3") & (conf["family"] == "y"), "yes"] = 3  # 2 of 5 stay away, y still supports
    rows = [(f"2020-0{month}-15", "g162", True, False, False, 0.5) for month in (1, 2, 3) for _ in range(10)]
    m = c.monthly_signals(measures_table(rows), conf).set_index("month")["conf_defections"]
    assert m[pd.Timestamp("2020-03-01")] == 0


def test_a_party_staying_away_counts_entirely():
    conf = confidence_votes()
    x2 = (conf["rollcall_id"] == "c2") & (conf["family"] == "x")
    conf.loc[x2, ["yes", "no", "abstain"]] = 0  # the whole party stays away instead of voting no
    rows = [(f"2020-0{month}-15", "g162", True, False, False, 0.5) for month in (1, 2, 3) for _ in range(10)]
    m = c.monthly_signals(measures_table(rows), conf).set_index("month")["conf_defections"]
    assert abs(m[pd.Timestamp("2020-02-01")] - 10 / 15) < 1e-9


def test_margin_only_when_opposed():
    positions = pd.DataFrame({
        "house": ["chamber"] * 4, "leg": [18] * 4, "rollcall_id": ["r1", "r1", "r2", "r2"],
        "date": pd.to_datetime(["2020-03-01"] * 4), "government_id": ["g162"] * 4,
        "family": ["pd", "lega", "pd", "lega"], "position": ["yes", "yes", "yes", "no"],
        "voters": [100, 80, 100, 80], "cohesion": [1.0] * 4, "in_majority": [True, False, True, False]})
    rollcalls = pd.DataFrame({"house": ["chamber"] * 2, "rollcall_id": ["r1", "r2"], "yes": [180, 100],
                              "no": [0, 80], "abstain": [0, 0], "approved": [True, True]})
    m = c.rollcall_measures(positions, rollcalls, pd.Series(dtype=bool)).set_index("rollcall_id")
    assert pd.isna(m.loc["r1", "margin"])  # the opposition voted with the majority: no margin to measure
    assert abs(m.loc["r2", "margin"] - 20 / 180) < 1e-9


def test_thin_margin_needs_enough_opposed_votes():
    rows = [("2020-03-02", "g162", True, False, False, 0.3)] + [("2020-03-02", "g162", True, False, False, None)] * 9
    m = c.monthly_signals(measures_table(rows), EMPTY_CONFIDENCE).iloc[0]
    assert m["n_agenda"] == 10 and pd.isna(m["thin_margin"])


def pressure_row(house, month="2022-04-01", **scores):
    r = {"house": house, "government_id": "g1", "month": pd.Timestamp(month)}
    r.update({f"score_{s}": None for s in c.SIGNALS})
    r.update({f"score_{s}": v for s, v in scores.items()})
    return r


def test_combined_pressure_counts_signals_in_alarm_in_both_houses():
    rows = [pressure_row("chamber", split=0.5, dissent=-1.0), pressure_row("senate", split=2.5, defeats=1.9)]
    april = c.combined_pressure(pd.DataFrame(rows)).iloc[0]
    assert april["pressure"] == 1
    assert april["worst_house"] == "senate" and april["worst_signal"] == "split"
    both = [pressure_row("chamber", split=3.0), pressure_row("senate", conf_defections=2.0)]
    assert c.combined_pressure(pd.DataFrame(both)).iloc[0]["pressure"] == 2


def test_combined_pressure_empty_without_scores():
    rows = [pressure_row("chamber", split=1.0), pressure_row("chamber", month="2022-05-01")]
    out = c.combined_pressure(pd.DataFrame(rows)).set_index("month")
    assert out.loc[pd.Timestamp("2022-04-01"), "pressure"] == 0
    assert pd.isna(out.loc[pd.Timestamp("2022-05-01"), "pressure"])


def test_partner_drift_counts_votes_with_the_opposition_against_the_partners():
    rows = [  # rollcall, family, position, in_majority
        ("r1", "a", "yes", True), ("r1", "b", "yes", True), ("r1", "o", "no", False),
        ("r2", "a", "no", True), ("r2", "b", "yes", True), ("r2", "o", "no", False),
        ("r3", "a", "yes", True), ("r3", "b", "yes", True), ("r3", "o", "yes", False),  # nobody divided
    ]
    positions = pd.DataFrame(rows, columns=["rollcall_id", "family", "position", "in_majority"]).assign(
        house="chamber", government_id="g1", date=pd.Timestamp("2021-07-15"), voters=10, cohesion=1.0)
    d = c.partner_drift(positions).set_index("family")
    assert d.loc["a", "divided"] == 2 and d.loc["a", "with_opposition"] == 1  # r1 with partners, r2 with opposition
    assert d.loc["b", "divided"] == 1 and d.loc["b", "with_opposition"] == 0  # r2: partner a and opposition agree
    assert "o" not in d.index


def test_every_government_has_an_end_and_its_events_have_a_source():
    ends = c.load_ends().set_index("government_id")
    events = pd.read_csv(c.REFERENCE / "government_events.csv")
    assert set(ends.index) == GOVERNMENTS
    assert set(ends["how"]) == {"partner_withdrawal", "party_decision", "referendum", "election", "in_office"}
    assert ends["end_date"].isna().tolist() == (ends["how"] == "in_office").tolist()
    assert events["government_id"].isin(GOVERNMENTS).all() and events["source"].str.len().gt(0).all()


def test_support_survives_absences_but_not_desertion():
    votes = pd.DataFrame([(17, 0, 0, 50), (2, 0, 0, 51), (0, 0, 0, 61), (1, 0, 27, 30), (21, 6, 0, 43)],
                         columns=["yes", "no", "abstain", "members"])
    # many absences; deserts; nobody votes; abstains; some rebels
    assert c.supports(votes).tolist() == [True, False, False, False, True]


def test_support_table_counts_families_that_stay_away():
    confidence = pd.DataFrame({"house": "senate", "rollcall_id": "v1", "date": pd.Timestamp("2016-03-02"),
                               "government_id": "g102", "family": ["pd"], "yes": [103], "no": [0], "abstain": [0]})
    groups = pd.DataFrame({"house": "senate", "group_id": ["gpd", "gz", "gmix"], "family": ["pd", "z", "mixed"]})
    t = c.support_table(confidence, memberships_of("senate", {"gpd": 113, "gz": 8, "gmix": 30}), groups)
    t = t.set_index("family")
    assert set(t.index) == {"pd", "z"}
    assert t.loc["pd", "members"] == 113 and t.loc["pd", "supports"]
    assert t.loc["z", "yes"] == 0 and not t.loc["z", "supports"]


def test_alarm_shares_leave_out_the_months_after_the_resignation():
    months = pd.to_datetime(["2019-01-01", "2019-12-01", "2020-06-01", "2020-07-01"])
    pressure = pd.DataFrame({"government_id": "g1", "month": months, "pressure": [1, 0, 2, 1]})
    ends = pd.DataFrame({"government_id": ["g1"], "end_date": pd.to_datetime(["2020-06-20"]), "how": ["referendum"]})
    s = c.alarm_shares(pressure, ends).set_index("period")
    assert s.loc["referendum", ["months", "alarms"]].tolist() == [2, 1]
    assert s.loc["other", ["months", "alarms"]].tolist() == [1, 1]


def test_past_scale_ignores_later_months():
    short = c.add_scores(thermometer_input([0, 1.0, 0, 2.0, 1.0]), past_scale=True)["score_split"].iloc[3]
    long = c.add_scores(thermometer_input([0, 1.0, 0, 2.0, 99.0]), past_scale=True)["score_split"].iloc[3]
    assert short == long


def departure_tables(moves):
    """Memberships of groups gx (10 members), gy, gmix (see moves: member number -> new group, date) with
    x and y in the majority from 2020-01-10 (confidence_votes)."""
    m = memberships_of("chamber", {"gx": 10, "gy": 8})
    later = []
    for i, (group, date) in moves.items():
        m.loc[m["member_id"] == f"gx_{i}", "end"] = pd.Timestamp(date) - pd.Timedelta(days=1)
        later.append(("chamber", 17, f"gx_{i}", group, pd.Timestamp(date), pd.NaT))
    m = pd.concat([m, pd.DataFrame(later, columns=m.columns)], ignore_index=True)
    groups = pd.DataFrame({"house": "chamber", "group_id": ["gx", "gx2", "gy", "gmix"], "family": ["x", "x", "y", "mixed"]})
    governments = pd.DataFrame({"government_id": ["g162"], "start": pd.to_datetime(["2019-09-04"])})
    return m, groups, governments


def test_departures_tell_group_exits_from_single_ones():
    moves = {i: ("gmix", "2020-01-20") for i in range(5)} | {5: ("gy", "2020-01-25"), 6: ("gx2", "2020-01-25")}
    d = c.departures(*departure_tables(moves), confidence_votes())
    assert len(d) == 6  # gx -> gx2 is the same family: not a departure
    assert d.loc[d["together"], "to_family"].tolist() == ["mixed"] * 5
    assert d.loc[~d["together"], "to_family"].tolist() == ["y"]


def test_departures_leave_out_dissolved_groups_and_parties_outside_the_majority():
    dissolved = c.departures(*departure_tables({i: ("gmix", "2020-01-20") for i in range(10)}), confidence_votes())
    assert dissolved.empty
    before = c.departures(*departure_tables({0: ("gmix", "2020-01-05")}), confidence_votes())
    assert before.empty  # before the first confidence vote there is no majority


def test_majority_seats_count_members_and_yes_votes():
    m, groups, _ = departure_tables({0: ("gmix", "2020-01-20")})
    confidence = confidence_votes()[["house", "rollcall_id", "date", "family", "yes"]]
    confidence = pd.concat([confidence, pd.DataFrame({"house": ["chamber"], "rollcall_id": ["c2"],
                            "date": pd.to_datetime(["2020-02-10"]), "family": ["mixed"], "yes": [1]})])
    s = c.majority_seats(confidence_votes(), confidence, m).set_index("rollcall_id")
    assert s.loc["c1", ["seats", "yes", "total"]].tolist() == [15, 15, 18]
    assert s.loc["c2", ["seats", "yes", "total"]].tolist() == [5, 6, 18]  # x withdrew; one of the Mixed group says yes


def test_departures_signal_is_per_hundred_majority_members():
    rows = [("2020-01-15", "g162", True, False, False, 0.5)] * 10 + [("2020-02-15", "g162", True, False, False, 0.5)] * 10
    d = pd.DataFrame({"house": "chamber", "government_id": "g162", "date": pd.to_datetime(["2020-01-20"] * 3)})
    seats = pd.DataFrame({"house": "chamber", "government_id": "g162", "rollcall_id": ["c1"],
                          "date": pd.to_datetime(["2020-01-10"]), "seats": [150], "yes": [150], "total": [300]})
    m = c.add_departures(c.monthly_signals(measures_table(rows), EMPTY_CONFIDENCE), d, seats).set_index("month")
    assert m["departures"].tolist() == [3 / 150, 0.0]


def test_after_leaving_reads_the_next_confidence_vote_of_the_same_government():
    left = pd.DataFrame({"house": "chamber", "government_id": ["g162", "g162", "g162", "g182"],
                         "date": pd.to_datetime(["2020-01-20"] * 3 + ["2021-03-01"]), "member_id": ["a", "b", "c", "d"]})
    confidence = pd.DataFrame({"house": "chamber", "government_id": ["g162", "g162", "g162"],
                               "rollcall_id": ["c0", "c1", "c2"], "family": "pd",
                               "date": pd.to_datetime(["2020-01-10", "2020-02-10", "2020-03-10"])})
    votes = pd.DataFrame({"house": "chamber", "rollcall_id": ["c0", "c1", "c1", "c2"], "member_id": ["a", "a", "b", "c"],
                          "choice": ["no", "yes", "abstain", "yes"]})
    assert c.after_leaving(left, votes, confidence).tolist() == ["yes", "no or abstain", "did not vote",
                                                                  "no later confidence vote"]


def group_votes(against: dict, members: int = 12, n: int = 40) -> pd.DataFrame:
    """n roll calls before 2020-06-01 on which members m0..m{members-1} of group g vote yes, except
    `against`: member -> number of roll calls on which they vote no."""
    rows = [("chamber", f"r{i}", pd.Timestamp("2020-05-01") + pd.Timedelta(days=i % 20), f"m{k}", "g",
             "no" if i < against.get(f"m{k}", 0) else "yes") for i in range(n) for k in range(members)]
    return pd.DataFrame(rows, columns=["house", "rollcall_id", "date", "member_id", "group_id", "choice"])


def test_rebels_before_leaving_compares_with_the_members_who_stayed():
    votes = group_votes({"m0": 10, "m1": 1, "m2": 1})
    left = pd.DataFrame({"house": "chamber", "government_id": "g162", "date": pd.Timestamp("2020-06-01"),
                         "member_id": ["m0", "m3"], "group_id": "g", "family": "pd", "together": False})
    r = c.rebels_before_leaving(left, votes).set_index("member_id")
    assert r.loc["m0", "against"] == 0.25 and r.loc["m0", "outlier"]
    assert r.loc["m3", "against"] == 0 and not r.loc["m3", "outlier"]


def test_rebels_before_leaving_skips_small_groups_and_few_votes():
    left = pd.DataFrame({"house": "chamber", "government_id": "g162", "date": pd.Timestamp("2020-06-01"),
                         "member_id": ["m0"], "group_id": "g", "family": "pd", "together": False})
    assert c.rebels_before_leaving(left, group_votes({}, members=5)).empty
    assert c.rebels_before_leaving(left, group_votes({}, n=10)).empty

