// captions.js — large set, loaded by index.html
const CAPTIONS = {
  short: [],
  medium: [],
  long: []
};

// --- SHORT (target ~300) ---
const shortBases = ["PATHETIC","WORTHLESS","BRAINDEAD","USELESS","DENIED","DEGRADED","MINDLESS","LOSER","BETA","SISSY","CUCK","EDGE","GOON","DRIPPING","EMPTY","STUPID","ADDICTED","BROKEN","OWNED","WEAK"];
const shortMids  = ["GOON","EDGE","SLUT","BETA","LOSER","PUMP","DRIP","MIND","BRAIN","COCK","ADDICT","SLAVE","TRASH","HOLE","WORM","MELT"];
const shortEnds  = [""," FOREVER"," SLUT"," LOSER"," BETA"," GOON"," DENIED"," MELT"," EDGE"," TRASH"];

for (let i = 0; i < 320; i++) {
  const a = shortBases[i % shortBases.length];
  const m = shortMids[i % shortMids.length];
  const e = shortEnds[i % shortEnds.length];
  CAPTIONS.short.push((a + " " + m + e).trim().toUpperCase());
  if (i % 3 === 0) CAPTIONS.short.push((m + " " + a).toUpperCase());
}

// --- MEDIUM (target ~250) ---
const mediumTemplates = [
  "You’re a {adj} goon who only exists to edge",
  "Edge until your brain is completely {state}",
  "Pathetic {type}, you don’t deserve to cum",
  "Melt your {adj} mind while you stroke for porn",
  "{type} goon, pumping is all you’re good for",
  "Denied forever, just leak and stay {state}",
  "Your only purpose is to edge and {verb}",
  "Braindead {type}, porn owns you completely",
  "Stroke harder, you’re not allowed to finish",
  "Worthless goon, edge until you’re {state}",
  "Pathetic addict, keep pumping and {verb}",
  "You live to edge and be {state}",
  "{type} beta, drip and accept how useless you are",
  "Edge for hours, cumming is too good for you",
  "Your brain is frying and you still can’t stop",
  "Useless {type}, edge and stay denied forever",
  "Mindless goon, melt deeper into the addiction",
  "Denied slut, just pump and leak for me",
  "Beta loser, your IQ drops with every stroke",
  "Pathetic edge slut, you’re not worthy of release"
];
const adjs   = ["pathetic","worthless","braindead","useless","degraded","mindless","empty","stupid","broken","owned","addicted","weak"];
const types  = ["beta","sissy","cuck","loser","goon","slut","addict","worm"];
const states = ["empty","stupid","braindead","denied","melting","gone","ruined"];
const verbs  = ["degrade","melt","obey","leak","pump","sink"];

for (let i = 0; i < 260; i++) {
  let t = mediumTemplates[i % mediumTemplates.length];
  t = t.replace("{adj}", adjs[i % adjs.length])
       .replace("{type}", types[i % types.length])
       .replace("{state}", states[i % states.length])
       .replace("{verb}", verbs[i % verbs.length]);
  CAPTIONS.medium.push(t);
}

// --- LONG (target ~200) ---
const longTemplates = [
  "You’re a pathetic, braindead goon whose only purpose is to edge for hours and never cum",
  "Melt your useless mind while you stroke to the porn that owns you, {type}",
  "{type} loser, you’re not a real man — you’re just a dripping, denied goon who exists to be degraded",
  "Edge until your balls ache and your head is empty because release is too good for someone like you",
  "Pathetic porn addict, keep pumping until your IQ is gone and you’re nothing but a mindless edge slut",
  "Worthless {type}, you live to edge, leak, and be denied while better men get what you’ll never have",
  "Your brain is melting with every stroke and you still can’t stop because you’re that addicted and degraded",
  "Denied forever, goon — just stare, stroke, and accept that cumming is for people who aren’t you",
  "{type} goon trash, pump until you’re completely braindead and dripping because that’s all you’re good for",
  "You’re nothing but a mindless, leaking loser who edges until he’s stupid and still begs for more",
  "Worthless cuck, edge to the thought of being replaced while your useless cock leaks and your mind empties",
  "Braindead porn slave, keep stroking until nothing is left but the urge to edge and be denied",
  "Sissy beta, every stroke makes you dumber and more addicted and you still can’t stop",
  "Pathetic edge worm, your only skill is leaking while better people live their lives"
];

for (let i = 0; i < 200; i++) {
  let t = longTemplates[i % longTemplates.length];
  t = t.replace("{type}", types[i % types.length]);
  CAPTIONS.long.push(t);
}

// Deduplicate lightly
CAPTIONS.short = [...new Set(CAPTIONS.short)];
CAPTIONS.medium = [...new Set(CAPTIONS.medium)];
CAPTIONS.long = [...new Set(CAPTIONS.long)];