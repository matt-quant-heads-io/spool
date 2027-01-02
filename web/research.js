import {icon} from './icons.js';
import {drawMesh} from './swarm.js';

document.querySelectorAll('[data-icon]').forEach(node => {node.innerHTML = icon(node.dataset.icon);});
const $ = id => document.getElementById(id);
const num = n => n.toLocaleString('en-US');
const pct = n => Number(n.toFixed(2)) + '%';
const text = (id, value) => { $(id).textContent = value; };
const show = (id, visible) => { $(id).hidden = !visible; };
const stages = {
  loading: ['Loading the models', 'Starting local inference for the selected roles.'],
  delegate: ['Planning the research', 'The orchestrator receives the question privately and briefs the managers.'],
  assign: ['Delegating to teams', 'Each manager turns the brief into a research assignment.'],
  investigate: ['Checking market evidence', 'Workers examine the contract, price levels and recent history.'],
  aggregate: ['Reconciling reports', 'Managers verify every worker report and summarize the evidence for the orchestrator.'],
  decide: ['Making the final call', 'The orchestrator weighs the managers’ findings and answers your question.'],
  prepare: ['Preparing the debate', 'Both teams read the request and check the same market snapshot.'],
  argument: ['Opening arguments', 'Each YES and NO advocate makes a case using its market observations.'],
  challenge: ['Challenges', 'Each agent questions a specific claim from its opponent.'],
  rebuttal: ['Rebuttals', 'Each agent responds to its opponent’s challenge and can correct its case.'],
  vote: ['Independent forecasts', 'Advocacy ends. Each agent weighs both cases and estimates the chance of YES.'],
  snapshot: ['Checking the contract', 'Getting a fresh Polymarket quote, order book and price history.'],
  initial: ['Researching the market', 'Agents read the request, choose a market tool and form an initial estimate.'],
  broadcast: ['Sharing research', 'Each agent shares its estimate with the rest of its group.'],
  questions: ['Asking follow-up questions', 'Agents choose a peer estimate and message its author.'],
  answers: ['Replying to peers', 'Authors check their inboxes and respond using their own evidence.'],
  review: ['Verifying final answers', 'Agents reconsider their forecasts using peer evidence. Spool checks every sender before counting the votes.'],
};
let current, renderer, example, timer, searchTimer, offset = 0, sequence = 0;

async function api(path = '', body) {
  const response = await fetch('/api/research' + path, body === undefined ? {} : {
    method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body),
  });
  if (!response.headers.get('content-type')?.startsWith('application/json')) {
    throw new Error('Research service unavailable. Refresh this page to reconnect.');
  }
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || 'The request failed.');
  return data;
}

function error(e) {
  text('error', e?.message || '');
  show('error', Boolean(e));
}

function draw(stats, midpoint, unit = 'agents') {
  text('verified', '✓ ' + num(stats.count) + ' counted');
  text('mean', pct(stats.mean));
  text('median', pct(stats.median));
  text('mid', pct(midpoint * 100));
  const gap = stats.mean - midpoint * 100;
  text('delta', (gap > 0 ? '+' : '') + Number(gap.toFixed(2)) + ' pp');
  const histogram = stats.histogram;
  const bins = Array.from({length: 20}, (_, i) => {
    const start = i * 5, end = i === 19 ? 100 : start + 4;
    return {start, end, n: histogram.slice(start, end + 1).reduce((a,b) => a+b, 0)};
  });
  const max = Math.max(...bins.map(b => b.n));
  const peak = bins.find(b => b.n === max);
  const label = b => b.start + '–' + b.end + '% YES · ' + num(b.n) + ' ' + (b.n === 1 ? unit.slice(0,-1) : unit);
  const reset = () => text('tip', 'Most common range · ' + label(peak));
  reset();
  $('bars').replaceChildren(...bins.map(b => {
    const btn = document.createElement('button'), bar = document.createElement('i');
    btn.setAttribute('aria-label', label(b));
    bar.style.height = b.n ? Math.max(1, 100 * b.n / max) + '%' : '0';
    btn.append(bar);
    btn.onfocus = btn.onpointerenter = btn.onclick = () => text('tip', label(b));
    btn.onblur = btn.onpointerleave = reset;
    return btn;
  }));
  $('split').replaceChildren(...[
    [stats.below, 'below 50%'], [stats.even, 'at 50%'], [stats.above, 'above 50%']
  ].map(([n, label]) => {
    const el = document.createElement('span'), strong = document.createElement('strong');
    strong.textContent = num(n);
    el.append(strong, label);
    return el;
  }));
}

function drawTeams(stats, forecasts) {
  show('teams', Boolean(stats || forecasts));
  if (!stats && !forecasts) return;
  $('teams').classList.toggle('proposals', Boolean(forecasts));
  const rows = forecasts
    ? Object.values(forecasts).map((p,i) => ['Group ' + (i+1), p])
    : Object.entries(teams).map(([side,label]) => [label + ' · ' + num(stats[side].count), stats[side].mean]);
  $('teams').replaceChildren(...rows.map(([label, p]) => {
    const row = document.createElement('div'), value = document.createElement('b');
    const track = document.createElement('span'), bar = document.createElement('i');
    value.textContent = pct(p) + ' YES';
    bar.style.width = p + '%';
    track.append(bar);
    row.append(label, value, track);
    return row;
  }));
}

async function search(start = 0) {
  const id = ++sequence;
  const params = new URLSearchParams({q: $('find').value, type: $('type').value, offset: start});
  try {
    const data = await api('/' + current.id + '/posts?' + params);
    if (id !== sequence) return;
    offset = start;
    $('posts').replaceChildren(...data.posts.map(p => {
      const tr = document.createElement('tr');
      tr.insertCell().textContent = p.sender;
      const board = tr.insertCell();
      if (current.protocol === 'debate' && p.board !== 'answers') {
        const pair = document.createElement('button');
        pair.textContent = p.board;
        pair.title = 'Follow this pair’s debate';
        pair.onclick = () => { $('find').value = p.board; $('type').value = ''; search(); };
        board.append(pair);
      } else board.textContent = p.board;
      tr.insertCell().textContent = p.message_type;
      const cell = tr.insertCell();
      const prose = current.answer_format === 'text';
      if (p.message_type === 'final_answer') {
        const answer = JSON.parse(p.message);
        if (!prose) {
          const label = document.createElement('b');
          label.textContent = answer.p + '% YES';
          cell.append(label);
        }
        cell.append(answer.text);
      } else if (['hierarchical','recursive','committee'].includes(current.protocol)) {
        const report = JSON.parse(p.message);
        cell.textContent = prose ? report.text : report.p + '% YES · ' + report.text;
      } else cell.textContent = p.message;
      return tr;
    }));
    const end = offset + data.posts.length;
    text('matches', data.total ? num(offset + 1) + '–' + num(end) + ' of ' + num(data.total) : 'No matching posts');
    $('prev').disabled = !offset;
    $('next').disabled = end >= data.total;
  } catch (e) { if (id === sequence) error(e); }
}

const labels = {peer_to_peer:'Peer-to-peer', hierarchical:'Hierarchical', debate:'Debate', recursive:'Recursive', committee:'Committee'};
const controls = new Map(Object.keys(labels).map(name => [name, $(name)]));
const protocolLabel = name => options?.[name]?.label || labels[name] || name.replaceAll('_', ' ');
const teams = {pro:'YES team', con:'NO team'};
const sequences = {
  peer_to_peer: ['snapshot','initial','broadcast','questions','answers','review'],
  hierarchical: ['snapshot','delegate','assign','investigate','aggregate','decide'],
};
let options, protocol, defaultProtocol, market, pending = false;
const custom = () => $('source').value === 'text';
const prompt = () => custom() ? 'What should the agents investigate?' : 'Ask a question about this market…';

function source(kind) {
  $('source').value = kind;
  show('materials', custom());
  show('market', !custom());
  show('extra', !custom());
  show('safety', !custom());
  show('taskNotice', custom());
  show('suggestions', !custom() && !current);
  $('question').maxLength = custom() ? 2000 : 300;
  $('question').placeholder = prompt();
  context(false);
}
$('ask').oninput = () => error();
$('source').onchange = () => {
  clearFollowup();
  source($('source').value);
  selectProtocol(protocol);
  error();
};
const sizes = {};
const mesh = drawMesh($('mesh'));
const modelName = name => name.split('/').pop();
const rounds = count => count + (count === 1 ? ' round' : ' rounds');

// New protocols can supply a label, route and ordered stage descriptions in
// settings(). The standard vote chart and board search need no custom view.
function setupProtocols() {
  for (const name of Object.keys(options)) {
    if (controls.has(name)) continue;
    const button = document.createElement('button');
    button.type = 'button';
    button.textContent = protocolLabel(name);
    document.querySelector('.modes').append(button);
    controls.set(name, button);
  }
  for (const [name,button] of controls) button.onclick = () => selectProtocol(name);
}

function selectProtocol(name) {
  if (!options?.[name] || options[name].disabled) return;
  if (protocol && protocol !== name && following) clearFollowup();
  protocol = name;
  for (const [id,button] of controls) button.setAttribute('aria-pressed', id === name);
  const tree = name === 'hierarchical', cfg = options[name], count = sizes[name];
  const unit = tree ? ' workers' : name === 'committee' ? ' members' : ' agents';
  text('count', (name === 'recursive' ? 'Up to ' : '') + num(count) + (count === 1 ? unit.slice(0,-1) : unit));
  let route = cfg.route || 'Broadcast your question to all ' + num(count) + ' agents.';
  if (tree) route = 'Message the ' + modelName(cfg.models.orchestrator) + ' orchestrator. It delegates to ' + cfg.managers + (cfg.managers === 1 ? ' manager.' : ' managers.');
  if (name === 'debate') route = 'YES and NO teams · ' + num(count / 2) + ' per side · ' + rounds(cfg.rounds) + ' of challenges and replies.';
  if (name === 'committee') route = cfg.groups + ' independent groups of ' + num(count / cfg.groups) + ' each send a forecast through a delegate to one judge.';
  if (custom() && name === 'debate') route = 'Two teams challenge each other’s evidence before voting independently.';
  if (custom() && name === 'committee') route = cfg.groups + ' groups send independent proposals to one judge.';
  if (name === 'recursive') route = count === 1 || !cfg.max_depth || cfg.max_calls < 3
    ? 'The lead answers alone with these limits.'
    : 'The lead can ask specialists for help · Depth limit ' + cfg.max_depth + ' · ' + num(cfg.max_calls) + ' model calls max.';
  text('route', cfg.unavailable || route);
  $('send').disabled = pending || Boolean(cfg.unavailable);
  mesh(name);
}

function selectMarket(item) {
  if (market && market.link !== item.link && following) clearFollowup();
  market = item;
  $('link').value = item.link;
  const ticker = item.ticker || (item.link === example.link ? 'NVDA' : 'Market');
  text('ticker', ticker);
  if (ticker === 'NVDA') {
    const nvidia = new Image();
    nvidia.src = '/assets/nvidia.svg';
    nvidia.alt = '';
    $('ticker').prepend(nvidia);
  }
  text('marketName', item.question || item.link);
  $('market').title = item.question || item.link;
}

function context(open) {
  show('notes', open);
  $('extra').setAttribute('aria-expanded', String(open));
  text('contextLabel', open ? 'Hide context' : $('notes').value ? 'Edit context' : 'Add context');
}

let following = false;
function clearFollowup() {
  following = false;
  $('notes').value = '';
  $('question').placeholder = prompt();
  context(false);
}

function rememberTurn() {
  const turn = document.createElement('article');
  const answer = document.createElement('p'), question = document.createElement('strong');
  question.textContent = current.question;
  answer.textContent = $('answer').textContent;
  turn.append(question, answer);
  $('thread').append(turn);
  show('thread', true);
}

$('followup').onclick = () => {
  if (pending || !current) return;
  source(current.answer_format === 'text' ? 'text' : 'market');
  selectProtocol(current.protocol);
  if (!custom()) selectMarket({link:current.link, question:current.contract});
  if (!custom() && !following && !$('notes').value.trim()) {
    $('notes').value = ('Previous question: ' + current.question + '\nPrevious answer: ' + $('answer').textContent).slice(0, 550);
  }
  following = true;
  $('question').placeholder = 'Ask a follow-up about this answer…';
  context(!custom());
  $('question').focus();
  $('compose').scrollIntoView({block:'center'});
};

function busy(value) {
  pending = value;
  for (const id of ['history','new','source','evidence','choices','market','extra','population','question','notes','followup'])
    $(id).disabled = value;
  for (const [name,button] of controls) {
    button.hidden = !options?.[name];
    const locked = Boolean(options?.[name]?.disabled);
    button.disabled = value || locked;
    button.title = locked ? 'Disabled in the server configuration' : '';
  }
  $('send').disabled = value || Boolean(options?.[protocol]?.unavailable);
}

function startChat() {
  if (!options || pending) return;
  clearTimeout(timer);
  sequence++;
  current = null;
  following = false;
  $('thread').replaceChildren();
  show('thread',false);
  error();
  show('intro', true);
  show('compose', true);
  show('reply', false);
  $('question').value = $('notes').value = $('evidence').value = $('choices').value = '';
  source('market');
  selectMarket(example);
  for (const [name, cfg] of Object.entries(options)) sizes[name] = cfg.size;
  selectProtocol(defaultProtocol);
  window.scrollTo(0,0);
}

function display(run) {
  clearTimeout(timer);
  const changed = current?.id !== run.id;
  current = run;
  const done = run.stage === 'complete', failed = run.stage === 'failed';
  const prose = run.answer_format === 'text';
  const tree = run.protocol === 'hierarchical', debate = run.protocol === 'debate';
  const recursive = run.protocol === 'recursive', committee = run.protocol === 'committee';
  const cfg = options[run.protocol] || {disabled:true};
  if (changed) {
    sequence++;
    error();
    const n = run.max_agents || run.members || run.workers || run.agents;
    if (n >= cfg.min && (cfg.max == null || n <= cfg.max) && (n-cfg.min)%cfg.step === 0) sizes[run.protocol] = n;
    source(prose ? 'text' : 'market');
    if (prose) $('choices').value = run.choices.join('\n');
    else selectMarket({question:run.contract,link:run.link});
    selectProtocol(cfg.disabled ? defaultProtocol : run.protocol);
    $('question').value = $('notes').value = '';
    $('question').placeholder = prose ? prompt() : 'Ask another question about this market…';
    context(false);
    $('breakdown').open = false;
    if ($('thread').hidden) window.scrollTo(0,0);
    else $('reply').scrollIntoView({block:'start'});
  }
  busy(!done && !failed);
  show('compose', done || failed);
  show('suggestions', false);
  show('intro', false);
  show('reply', true);
  show('activity', !done && !failed);
  show('answer', done);
  show('result', done);
  show('followup', !cfg.disabled);
  const title = tree ? 'Orchestrator' : committee ? 'Committee judge' : recursive ? 'Recursive lead' : protocolLabel(run.protocol);
  const limit = recursive && !done;
  const population = limit ? run.max_agents : run.agents;
  text('label', title + ' · ' + (debate ? rounds(run.rounds) : modelName(run.model)) + ' · ' + (limit ? 'Up to ' : '') + num(population) + (population === 1 ? ' agent' : ' agents'));
  text('asked', run.question);
  text('context', run.notes);
  show('contract', !prose);
  if (!prose) {
    text('contract', (run.contract === run.question ? 'Polymarket' : run.contract) + ' ↗');
    $('contract').href = run.link;
  }
  text('when', run.as_of ? 'Snapshot · ' + new Date(run.as_of).toLocaleString() : '');
  if (failed) {
    $('question').value = run.question;
    $('notes').value = run.notes;
    context(Boolean(run.notes));
    error(new Error(run.error));
    return;
  }
  if (!done) {
    let phases = sequences[run.protocol] || ['snapshot', ...Object.keys(cfg.stages || {})];
    if (debate) {
      phases = ['snapshot','prepare','argument'];
      for (let i = 1; i <= run.rounds; i++) phases.push('challenge_'+i,'rebuttal_'+i);
      phases.push('vote');
    } else if (run.protocol === 'peer_to_peer' && !cfg.channels.peer.direct_messages) {
      phases = ['snapshot','initial','broadcast','review'];
    }
    if (recursive) {
      const levels = Array.from({length:run.max_depth+1}, (_,i) => i);
      phases = ['snapshot', ...levels.map(i=>'assess_'+i), ...levels.reverse().map(i=>'resolve_'+i)];
    }
    const [stage,number] = debate || recursive ? run.stage.split('_') : [run.stage];
    const [label,hint] = cfg.stages?.[stage] || stages[stage] || [run.stage.replaceAll('_', ' '), ''];
    const suffix = recursive ? ' · Depth ' + number : ' · Round ' + number + ' of ' + run.rounds;
    const title = prose ? ({starting:'Preparing the task', initial:'Reviewing evidence',
      investigate:'Checking evidence', vote:'Independent answers'}[stage] || label) : label;
    text('phase', number ? title + suffix : title);
    text('explain', prose && stage !== 'loading' ? 'Agents are working from the supplied evidence.' : hint);
    text('amount', run.total ? num(run.done) + ' / ' + num(run.total) : '');
    if (run.total && phases.includes(run.stage)) $('progress').value = (phases.indexOf(run.stage) + run.done / run.total) / phases.length;
    else $('progress').removeAttribute('value');
    timer = setTimeout(refresh, 1200);
    return;
  }
  for (const id of ['plot','split','limits']) show(id, !prose);
  show('votes', prose);
  if (prose) {
    text('answer', run.answer);
    const stats = run.worker_stats || run.committee_stats || run.specialist_stats || run.stats;
    text('distribution', run.worker_stats ? 'Worker reports' : run.committee_stats ? 'Group proposals'
      : run.specialist_stats ? 'Specialist reports' : 'Final answers');
    text('verified', num(stats.count) + ' counted');
    show('teams', false);
    const votes = Object.entries(stats.counts).sort((a,b) => b[1] - a[1]);
    $('votes').replaceChildren(...votes.map(([answer,count]) => {
      const row = document.createElement('div'), tally = document.createElement('b');
      tally.textContent = num(count);
      row.append(answer, tally);
      return row;
    }));
  } else {
    text('answer', run.decision ? run.decision.p + '% YES. ' + run.decision.text
      : 'The swarm estimates a ' + pct(run.stats.mean) + ' chance of YES, compared with a market midpoint of ' + pct(run.midpoint * 100) + '.');
    const heading = committee ? 'Group forecasts' : recursive ? (run.specialists ? 'Specialist reports' : 'Lead forecast')
      : tree ? 'Worker estimates' : debate ? 'After the debate' : 'Final answers';
    text('distribution', heading);
    drawTeams(run.team_stats, run.forecasts);
    draw(run.worker_stats || run.committee_stats || run.specialist_stats || run.stats, run.midpoint, committee ? 'groups' : 'agents');
  }
  const details = [];
  if (!recursive && run.usage?.calls) details.push(num(run.usage.calls) + ' model calls');
  if (recursive) {
    details.push(num(run.agents) + ' of ' + num(run.max_agents) + ' agents used', 'Agents by depth · ' + run.depth_counts.join(' → '),
      num(run.call_attempts) + ' of ' + num(run.max_calls) + ' model calls used');
  }
  if (tree || debate || recursive || committee) {
    const counts = {orchestrator:1,manager:run.managers,worker:run.workers,lead:1,specialist:run.specialists,
      member:run.members,delegate:run.groups,judge:1};
    for (const [role,model] of Object.entries(run.models)) {
      const count = debate ? run.agents / 2 : counts[role];
      details.push(num(count) + ' × ' + (teams[role] || role) + ' · ' + modelName(model));
    }
    details.push(num(run.traffic.direct || 0)+' direct messages',num(run.traffic.board || 0)+' board posts');
  }
  details.push(...Object.entries(run.tools).map(([name,n]) => name + ' × ' + num(n)));
  $('operations').replaceChildren(...details.map(value => {
    const span = document.createElement('span');
    span.textContent = value;
    return span;
  }));
  show('render', !prose && Boolean(renderer) && run.protocol === 'peer_to_peer' && !run.private_final);
  text('disclosure', 'Optional · Share the contract, statistics and matching public posts with ' + renderer + ' via OpenRouter. Posts can reflect your notes.');
  text('summary', run.summary || '');
  show('summarize', !run.summary);
  const hasPosts = Boolean(run.stats.boards);
  show('boards', hasPosts);
  $('find').value = '';
  const filters = debate ? {argument:'Arguments',challenge:'Challenges',rebuttal:'Rebuttals'}
    : committee ? {proposal:'Group forecasts',research:'Research'} : {research:'Research'};
  $('type').replaceChildren(...Object.entries({final_answer:'Final answers',...filters,'':'All public posts'})
    .map(([key,label]) => new Option(label,key)));
  $('type').value = debate || committee ? '' : run.private_final ? 'research' : 'final_answer';
  if (hasPosts) search();
}

async function refresh() {
  try {
    const status = await api();
    error();
    const first = !options;
    options = status.protocols;
    renderer = status.renderer;
    defaultProtocol = status.default_protocol;
    if (first) {
      setupProtocols();
      example = status.default;
      busy(false);
      startChat();
    }
    if (status.run && (status.run.id === current?.id || !['complete','failed'].includes(status.run.stage))) {
      display(status.run);
    } else if (status.busy) {
      busy(true);
      text('route','A swarm is running in the dashboard.');
      timer = setTimeout(refresh, 2000);
    } else {
      busy(false);
      selectProtocol(!options[protocol] || options[protocol].disabled ? defaultProtocol : protocol);
    }
  } catch(e) { error(e); timer = setTimeout(refresh, 4000); }
}

function listButton(label, detail, action) {
  const node = document.createElement('button');
  const small = document.createElement('small');
  small.textContent = detail;
  node.append(label, small);
  node.onclick = action;
  return node;
}

$('history').onclick = async () => {
  $('recent').showModal();
  text('chats','Loading history…');
  try {
    const chats = await api('/history');
    $('chats').replaceChildren(...chats.map(run => listButton(run.question,
      protocolLabel(run.protocol) + ' · ' + new Date(run.completed).toLocaleString(), async () => {
        try {
          const previous = await api('/'+run.id);
          $('recent').close();
          startChat();
          display(previous);
        } catch { text('chats','This run could not be verified.'); }
      })));
    if (!chats.length) text('chats','Your completed chats will appear here.');
  } catch(e) { text('chats',e.message); }
};

$('market').onclick = async () => {
  $('link').value = market.link;
  $('markets').showModal();
  const items = $('catalog');
  const button = item => listButton(item.question, item.ticker, () => {
    selectMarket(item);
    $('markets').close();
  });
  items.replaceChildren(button({...example,ticker:'NVDA'}));
  try {
    const response = await fetch('/api/markets');
    if (!response.ok) throw new Error();
    const markets = await response.json();
    for (const item of markets) if (item.url !== example.link)
      items.append(button({question:item.question,link:item.url,ticker:item.ticker}));
  } catch {
    items.append('Live listings are unavailable. You can paste a contract link above.');
  }
};
$('setLink').onsubmit = e => {
  e.preventDefault();
  const link = $('link').value.trim();
  if (link !== market.link) selectMarket(link === example.link ? example : {link});
  $('markets').close();
};
$('population').onclick = () => {
  const cfg = options[protocol], tree = protocol === 'hierarchical';
  Object.assign($('agents'), {min:cfg.min,step:cfg.step,value:sizes[protocol]});
  if (cfg.max == null) $('agents').removeAttribute('max');
  else $('agents').max = cfg.max;
  text('sizeLabel',tree ? 'Workers' : protocol === 'committee' ? 'Members' : protocol === 'recursive' ? 'Agent limit' : 'Agents');
  const hints = {
    hierarchical:'Each manager can supervise 1 to 100 workers.',
    recursive:'The lead counts toward the limit of ' + cfg.max_agents + '. Agents can ask up to ' + cfg.max_children + ' specialists for help at uncertainty ' + cfg.uncertainty_threshold + '/100 or higher.',
    committee:'Choose a multiple of ' + cfg.groups + '. Each group has one additional delegate. A separate judge evaluates all forecasts.',
    peer_to_peer:'Choose at least 16 agents in groups of eight.' + (cfg.max == null ? '' : ' This host allows up to ' + num(cfg.max) + ' peers.'),
    debate:'Choose an even number from 2 to 10,000. Each YES agent faces one NO agent for ' + rounds(cfg.rounds) + '.',
  };
  text('bounds',hints[protocol] || 'Choose ' + cfg.min + ' to ' + num(cfg.max) + ' agents in steps of ' + cfg.step + '.');
  $('roles').replaceChildren();
  for (const [role, model] of Object.entries(cfg.models)) {
    const line = document.createElement('b'), access = document.createElement('p');
    const rules = cfg.channels[role];
    line.textContent = (teams[role] || role[0].toUpperCase()+role.slice(1)) + (role === 'manager' ? ' × '+cfg.managers : '') + ' · '+modelName(model);
    access.textContent = [rules.direct_messages && 'Direct messages',rules.read_boards && 'Read boards',rules.post_boards && 'Post to boards'].filter(Boolean).join(' · ');
    $('roles').append(line,access);
  }
  $('settings').showModal();
};
$('setCount').onsubmit = e => {
  e.preventDefault();
  sizes[protocol] = Number($('agents').value);
  selectProtocol(protocol);
  $('settings').close();
};
for (const btn of document.querySelectorAll('.close')) btn.onclick = () => btn.closest('dialog').close();
$('extra').onclick = () => {
  context($('notes').hidden);
  if (!$('notes').hidden) $('notes').focus();
};
$('new').onclick = startChat;
for (const btn of document.querySelectorAll('#suggestions button')) btn.onclick = () => {
  if (!market || pending) return;
  $('question').value = btn.dataset.prompt || market.question || 'What probability do you assign to YES on this contract?';
  $('question').focus();
};
$('question').onkeydown = event => {
  if (event.key === 'Enter' && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    $('ask').requestSubmit();
  }
};
$('ask').onsubmit = async e => {
  e.preventDefault();
  if (pending || !options || options[protocol].unavailable) return;
  const payload = {protocol, question:$('question').value, agents:sizes[protocol]};
  if (custom()) {
    payload.answer_format = 'text';
    payload.evidence = $('evidence').value;
    if (following) {
      payload.evidence = [payload.evidence, 'Previous question: ' + current.question,
        'Previous answer: ' + current.answer].filter(Boolean).join('\n');
      if (payload.evidence.length > $('evidence').maxLength) {
        error(new Error('Shorten the evidence to fit the previous question and answer within 12,000 characters.'));
        return;
      }
    }
    payload.choices = $('choices').value.split('\n').map(s => s.trim()).filter(Boolean);
  } else {
    payload.link = market.link;
    payload.notes = $('notes').value;
  }
  busy(true);
  error();
  try {
    const next = await api('',payload);
    if (following) rememberTurn();
    else {
      $('thread').replaceChildren();
      show('thread',false);
    }
    following = false;
    display(next);
  } catch(e) { busy(false); error(e); }
};
$('prev').onclick = () => search(Math.max(0, offset - 10));
$('next').onclick = () => search(offset + 10);
$('type').onchange = () => search();
$('find').oninput = () => {
  clearTimeout(searchTimer);
  searchTimer = setTimeout(() => search(), 200);
};
$('summarize').onclick = async () => {
  const run = current;
  $('summarize').disabled = true;
  text('summary', 'Reading the boards…');
  try {
    const data = await api('/' + run.id + '/summary', {});
    if (run === current) { text('summary', data.summary); show('summarize', false); }
  } catch(e) { if (run === current) text('summary', e.message); }
  finally { $('summarize').disabled = false; }
};
busy(true); refresh();
