/* Shared by bullpen.html and live.html. No build step and no stored MLB data: the pages
   ask the MLB Stats API from the viewer's own browser. Tested with Node in
   tests/test_bullpen_dashboard.py and tests/test_live_dashboard.py. */
"use strict";
const RULES = {
  // Relievers with 5+ LIDOM outings, listed for the game, who had pitched in the past 14 days:
  // 150 regular-season games through 2026-12-22. "used" of "listed" is how often a manager
  // used a reliever in that spot.
  workedMax: 20,       // 21+ pitches yesterday: likely down
  twoDaysMax: 25,      // 26+ pitches two days ago: likely down
  idleDays: 14,
  used: { rested: [1227, 3249], worked: [190, 769], down: [25, 367] },
  leagueOuting: 14,    // median relief outing, pitches
  leagueNeed: 90,      // median relief pitches per team game
};
const LEAGUE = 131;
const LIST = 10; // rows shown before "Show more"

function addDays(iso, n) {
  const d = new Date(iso + "T12:00:00Z");
  d.setUTCDate(d.getUTCDate() + n);
  return d.toISOString().slice(0, 10);
}
function daysBetween(a, b) {
  return Math.round((Date.parse(b + "T12:00:00Z") - Date.parse(a + "T12:00:00Z")) / 864e5);
}
function median(xs) {
  if (!xs.length) return null;
  const s = [...xs].sort((a, b) => a - b), m = s.length >> 1;
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
}
/* Short name of the league a game was in. */
function leagueLabel(league, sport) {
  if (league && league.id === LEAGUE) return "LIDOM";
  const known = { "Mexican League": "LMB", "Liga Venezuela Beisbol Profesional": "LVBP", "Arizona Fall League": "AFL" };
  return known[league && league.name] || (sport && sport.abbreviation) || (league && league.name) || "?";
}
/* ERA, WHIP and K/9 over a pitcher's last five outings before `date`, in any league. */
function lastFive(rows, date) {
  const five = rows.filter((r) => r.date < date).sort((a, b) => (a.date < b.date ? -1 : a.date > b.date ? 1 : 0)).slice(-5);
  if (!five.length) return null;
  const sum = (k) => five.reduce((a, r) => a + r[k], 0), outs = sum("outs"), leagues = {};
  for (const r of five) leagues[r.where] = (leagues[r.where] || 0) + 1;
  return {
    n: five.length, leagues, allMlb: five.every((r) => r.where === "MLB"),
    era: outs ? sum("er") * 27 / outs : null, whip: outs ? (sum("hits") + sum("walks")) * 3 / outs : null,
    k9: outs ? sum("strikeouts") * 27 / outs : null,
  };
}
/* Flatten one person from the people endpoint into game rows, one per game. */
function gameRows(person) {
  const rows = new Map();
  for (const block of person.stats || []) {
    for (const sp of block.splits || []) {
      const s = sp.stat || {}, pk = sp.game && sp.game.gamePk;
      rows.set(pk, {
        pk, date: sp.date, team: sp.team && sp.team.id, league: sp.league && sp.league.id,
        pitches: s.numberOfPitches || 0, start: (s.gamesStarted || 0) > 0,
        saves: s.saves || 0, holds: s.holds || 0, outs: s.outs || 0, er: s.earnedRuns || 0,
        hits: s.hits || 0, walks: s.baseOnBalls || 0, strikeouts: s.strikeOuts || 0,
        where: leagueLabel(sp.league, sp.sport),
      });
    }
  }
  return [...rows.values()].sort((a, b) => (a.date < b.date ? -1 : a.date > b.date ? 1 : 0));
}
/* Availability from pitches thrown one and two days ago. */
function statusFor(yesterday, twoDaysAgo, pitchedYesterday, pitchedTwoDaysAgo) {
  const y = pitchedYesterday ?? yesterday > 0, t = pitchedTwoDaysAgo ?? twoDaysAgo > 0;
  if ((y && t) || yesterday > RULES.workedMax) return "down";
  if (!y && twoDaysAgo > RULES.twoDaysMax) return "down";
  return y ? "worked" : "rested";
}
/* Everything the screen needs about one pitcher before games on `date`. */
function armFacts(person, date, joined) {
  const rows = gameRows(person).filter((r) => r.date < date);
  const on = (n) => rows.filter((r) => r.date === addDays(date, -n));
  const week = [5, 4, 3, 2, 1].map((n) => {
    const g = on(n);
    return g.length ? g.reduce((a, r) => a + r.pitches, 0) : null;
  });
  const last = rows[rows.length - 1] || null;
  const recent = rows.slice(-4);
  const starter = recent.length > 0 && recent.filter((r) => r.start).length * 2 >= recent.length;
  const relief = rows.filter((r) => !r.start && r.league === LEAGUE);
  const enough = relief.length >= 3;
  return {
    id: person.id, name: person.fullName, hand: (person.pitchHand || {}).code || "",
    joined: joined || null, week, last, starter,
    restDays: last ? daysBetween(last.date, date) - 1 : null,
    status: statusFor(week[4] || 0, week[3] || 0, week[4] !== null, week[3] !== null),
    usual: enough ? median(relief.map((r) => r.pitches)) : null,
    outings: relief.length,
    saves: relief.reduce((a, r) => a + r.saves, 0),
    holds: relief.reduce((a, r) => a + r.holds, 0),
    idle: !joined && (!last || daysBetween(last.date, date) > RULES.idleDays),
  };
}
/* Median relief pitches per game for one team, from its own pitchers' logs. */
function usualNeed(people, teamId, date) {
  const byGame = new Map();
  for (const p of people) {
    for (const r of gameRows(p)) {
      if (r.team === teamId && r.date < date && !r.start) {
        byGame.set(r.pk, (byGame.get(r.pk) || 0) + r.pitches);
      }
    }
  }
  return byGame.size >= 10 ? median([...byGame.values()]) : RULES.leagueNeed;
}
/* How many days in a row a team plays, starting on `date`. */
function runLength(gameDates, date) {
  let n = 0;
  while (gameDates.has(addDays(date, n))) n += 1;
  return n;
}
function teamBudget(arms, need, run) {
  const pen = arms.filter((a) => !a.starter && !a.idle);
  const pick = (s) => pen.filter((a) => a.status === s)
    .sort((a, b) => b.saves + b.holds - a.saves - a.holds || a.name.localeCompare(b.name));
  const rested = pick("rested");
  return {
    rested, worked: pick("worked"), down: pick("down"),
    starters: arms.filter((a) => a.starter && !a.idle).sort((a, b) => b.restDays - a.restDays),
    idle: arms.filter((a) => a.idle),
    restedPitches: Math.round(rested.reduce((s, a) => s + (a.usual ?? RULES.leagueOuting), 0)),
    need: Math.round(need), run, runNeed: Math.round(need * run),
  };
}

const TEAMS = {
  667: { name: "Águilas Cibaeñas", short: "Águilas", color: "#e2a900" },
  668: { name: "Toros del Este", short: "Toros", color: "#d9661f" },
  669: { name: "Estrellas Orientales", short: "Estrellas", color: "#1c8a4d" },
  670: { name: "Gigantes del Cibao", short: "Gigantes", color: "#7a3f2a" },
  671: { name: "Leones del Escogido", short: "Escogido", color: "#c8202f" },
  672: { name: "Tigres del Licey", short: "Licey", color: "#1f5fbf" },
};
/* Pitchers taken in the Dec 23, 2026 reinforcement draft. MLB's rosters still listed them with
   Toros and Gigantes on Dec 24. Delete this list once the API shows the new teams.
   Sources: diariolibre.com and bajotecho.digital, 2026-12-23. */
const JOINED = [
  [669, 685377], [669, 666007], [669, 594029],
  [672, 570488], [672, 666768], [672, 665734], [672, 673111],
  [671, 672710], [671, 681808, "2027-01-02"], [671, 680983], [671, 594056], [671, 666802],
  [667, 503449], [667, 672442], [667, 682274], [667, 650654], [667, 692983],
].map(([team, id, from]) => ({ team, id, from: from || null, date: "2026-12-23" }));
const seasonOf = (iso) => Number(iso.slice(0, 4)) - (Number(iso.slice(5, 7)) < 7 ? 1 : 0);

const LOG_FIELDS = "people,id,fullName,pitchHand,code,stats,splits,date,team,league,name,sport,abbreviation,game,gamePk,stat," +
  "numberOfPitches,gamesStarted,saves,holds,outs,earnedRuns,hits,baseOnBalls,strikeOuts";

/* Each page defines get(path), which returns the Stats API's JSON. */
async function loadSchedule(anchor) {
  const q = `schedule?sportId=17&leagueId=${LEAGUE}&startDate=${addDays(anchor, -10)}&endDate=${addDays(anchor, 24)}` +
    "&hydrate=venue&fields=dates,date,games,gamePk,gameDate,gameType,status,detailedState,resumedFromDate,teams,home,away,team,id,name,venue";
  const j = await get(q);
  return (j.dates || []).flatMap((d) => d.games.map((g) => ({
    date: d.date, pk: g.gamePk, start: g.gameDate, state: g.status.detailedState,
    resumed: Boolean(g.resumedFromDate), home: g.teams.home.team.id, away: g.teams.away.team.id,
    venue: g.venue ? g.venue.name : "",
  }))).filter((g) => TEAMS[g.home] && TEAMS[g.away] && !/Postponed|Cancel/.test(g.state));
}
async function loadPen(team, season) {
  const f = "&fields=roster,person,id,position,type";
  const [active, full] = await Promise.all(["active", "fullSeason"].map((t) =>
    get(`teams/${team}/roster?rosterType=${t}&season=${season}${f}`)));
  const ids = (j) => (j.roster || []).filter((x) => x.position.type === "Pitcher").map((x) => x.person.id);
  const now = new Set(ids(active));
  const joined = new Map(JOINED.filter((x) => x.team === team).map((x) => [x.id, x]));
  const all = [...new Set([...now, ...ids(full), ...joined.keys()])].sort((a, b) => a - b);
  // gameType matters: without it the API returns regular-season games only.
  const j = await get(`people?personIds=${all.join(",")}&hydrate=stats(group=[pitching],type=[gameLog],season=${season},sportId=17,gameType=[R,L,W])` +
    "&fields=" + LOG_FIELDS);
  return { people: j.people || [], now, joined };
}

/* ---- Air ---------------------------------------------------------------------------
   Same formulas as src/pitchwx/weather/density.py and wind.py. */
function airDensity(tempF, dewpointF, altimeterInHg, elevationFt) {
  const n = 0.190284, k = Math.pow(1013.25, n) * 0.0065 / 288;
  const pressure = Math.pow(Math.pow(altimeterInHg * 33.8639, n) - k * elevationFt * 0.3048, 1 / n) + 0.3;
  const kelvin = (tempF - 32) / 1.8 + 273.15, dew = (dewpointF - 32) / 1.8;
  const vapor = 6.112 * Math.exp(17.67 * dew / (dew + 243.5));
  return (pressure - vapor) * 100 / (287.05 * kelvin) + vapor * 100 / (461.5 * kelvin);
}
/* Where the wind blows on the field; null when it is calm or its direction is unknown. */
function windKey(fromDeg, mph, centerFieldDeg) {
  if (fromDeg === null || fromDeg === undefined || !mph) return null;
  const rel = ((fromDeg + 180 - centerFieldDeg) % 360 + 540) % 360 - 180; // + is toward right field
  const side = rel > 0 ? "right" : "left", size = Math.abs(rel);
  if (size <= 22.5) return "out_center";
  if (size <= 67.5) return "out_" + side;
  if (size <= 112.5) return "cross_" + side;
  if (size <= 157.5) return side === "right" ? "in_left" : "in_right";
  return "in_center";
}
/* Average density of the air a pitcher has thrown in, weighted by pitches. */
function usualAir(person, date, airGames) {
  let sum = 0, n = 0;
  for (const r of gameRows(person)) {
    if (r.date < date && airGames[r.pk]) { sum += airGames[r.pk] * r.pitches; n += r.pitches; }
  }
  return n ? sum / n : null;
}
/* What tonight's air does to a pitcher: percent and inches on the pitch it moves most.
   Movement changes about 1% for each 1% of density (MLB 2022-2026: 1.00, SE 0.02).
   Denser air means more movement, which helps. */
function airEffect(now, usual, moves, ref) {
  if (!now || !usual) return null;
  const pct = (now / usual - 1) * 100;
  let best = null;
  const total = Object.values(moves || {}).reduce((a, m) => a + m.n, 0);
  for (const [type, m] of Object.entries(moves || {})) {
    if (m.n >= 10 && m.n >= total * 0.1 && (!best || m.inches > best.inches)) best = { type, inches: m.inches };
  }
  const size = Math.abs(pct) < 0.5 ? "same" : Math.abs(pct) < 1.5 ? "little" : "more";
  return {
    pct, size, helps: pct > 0, type: best && best.type,
    inches: best ? best.inches * (now - usual) / ref : null,
  };
}

/* ---- Live game --------------------------------------------------------------------- */
const FASTBALLS = ["FF", "SI"];
/* Rules from src/pitchwx/lidom/alerts.py, with the wOBA points each cost MLB pitchers. */
const LIVE = { window: 5, first: 8, light: 2.0, fading: 1.5, flat: 3.0, mislabel: 4.0, cost: { light: 18, fading: 13, flat: 19 } };

/* One row per pitch from a live feed, in order. */
function livePitches(feed) {
  const rows = [];
  for (const play of ((feed.liveData || {}).plays || {}).allPlays || []) {
    const m = play.matchup || {}, a = play.about || {};
    for (const e of play.playEvents || []) {
      if (!e.isPitch) continue;
      const d = e.pitchData || {}, b = d.breaks || {};
      const across = b.breakHorizontal, up = b.breakVerticalInduced;
      rows.push({
        pid: (m.pitcher || {}).id, name: (m.pitcher || {}).fullName, hand: (m.pitchHand || {}).code || "",
        half: a.halfInning, inning: a.inning, type: ((e.details || {}).type || {}).code || null,
        mph: d.startSpeed ?? null,
        inches: across === undefined || up === undefined ? null : Math.hypot(across, up),
      });
    }
  }
  return rows;
}
const mean = (xs) => (xs.length ? xs.reduce((a, b) => a + b, 0) / xs.length : null);
/* Average speed and movement by pitch type for each pitcher; movement put in reference air. */
function addMoves(into, rows, density, ref) {
  for (const r of rows) {
    if (!r.type || r.inches === null) continue;
    const mine = into[r.pid] ||= {}, t = mine[r.type] ||= { n: 0, sum: 0 };
    t.n += 1;
    t.sum += r.inches * (density ? ref / density : 1);
  }
  return into;
}
function finishMoves(mine) {
  return Object.fromEntries(Object.entries(mine || {}).map(([k, t]) => [k, { n: t.n, inches: t.sum / t.n }]));
}
/* A pitcher's main fastball tonight and which rules his last five meet right now. */
/* Leave out "fastballs" far under his own median so far tonight: LIDOM's live feed sometimes
   labels a changeup as one, and one or two in five can look like lost speed. */
function samePitch(rows) {
  return rows.filter((r, i) => r.mph > median(rows.slice(0, i + 1).map((x) => x.mph)) - LIVE.mislabel);
}
function fastballWatch(rows, season, moves, now, ref) {
  const fast = rows.filter((r) => FASTBALLS.includes(r.type) && r.mph !== null);
  const known = FASTBALLS.filter((t) => season && season[t] && season[t].n >= 25)
    .sort((a, b) => season[b].n - season[a].n)[0];
  const count = {};
  for (const r of fast.slice(0, LIVE.first)) count[r.type] = (count[r.type] || 0) + 1;
  const type = known || Object.keys(count).sort((a, b) => count[b] - count[a])[0] || null;
  const mine = samePitch(fast.filter((r) => r.type === type)), last = mine.slice(-LIVE.window);
  const full = last.length === LIVE.window;
  const out = {
    type, speeds: mine.map((r) => r.mph), seasonMph: known ? season[known].mph : null,
    nowMph: full ? mean(last.map((r) => r.mph)) : null,
    startMph: mine.length >= LIVE.first + LIVE.window ? mean(mine.slice(0, LIVE.first).map((r) => r.mph)) : null,
    nowIn: null, usualIn: null, airIn: null, flags: [],
  };
  const inches = last.map((r) => r.inches).filter((x) => x !== null), base = type && moves && moves[type];
  if (full && inches.length === LIVE.window) out.nowIn = mean(inches);
  if (base && base.n >= 25) {
    out.usualIn = base.inches * (now ? now / ref : 1);
    out.airIn = out.usualIn - base.inches;
  }
  if (out.startMph !== null && out.nowMph <= out.startMph - LIVE.fading) out.flags.push("fading");
  if (out.seasonMph !== null && out.nowMph !== null && out.nowMph <= out.seasonMph - LIVE.light) out.flags.push("light");
  if (out.usualIn !== null && out.nowIn !== null && out.nowIn <= out.usualIn - LIVE.flat) out.flags.push("flat");
  return out;
}
/* Tonight's pitchers for one side, in order. The home team pitches in the top half. */
function usedTonight(rows, side) {
  const half = side === "home" ? "top" : "bottom", seen = new Map();
  for (const r of rows) {
    if (r.half !== half) continue;
    if (!seen.has(r.pid)) seen.set(r.pid, { pid: r.pid, name: r.name, hand: r.hand, pitches: 0 });
    seen.get(r.pid).pitches += 1;
  }
  return [...seen.values()];
}
