import React from "react";
import {
  AbsoluteFill,
  Audio,
  Composition,
  Easing,
  interpolate,
  registerRoot,
  staticFile,
  useCurrentFrame,
} from "remotion";
import "./demo.css";
import claude from "./live-handoff.json";
import codex from "./codex-handoff.json";
import swarm from "./swarm-run.json";
import narration from "./narration.json";

const FPS = 30;
const scenes = [
  { label: "Close the laptop", duration: 330 },
  { label: "Open a fresh chat", duration: 240 },
  { label: "Carry the project memory over", duration: 360 },
  { label: "Pick up the PR in Codex", duration: 360 },
  { label: "Send the agents to work", duration: 300 },
  { label: "Audit the work", duration: 390 },
  { label: "Get started", duration: 180 },
];
const totalFrames = scenes.reduce((sum, scene) => sum + scene.duration, 0);

function memoryLine(phrase: string) {
  const line = codex.context
    .split(/\r?\n/)
    .map((entry) => entry.trim().replace(/^(-|\d+\.) +/, ""))
    .find((entry) => entry.startsWith(phrase));
  if (!line) throw new Error("Missing recorded memory: " + phrase);
  return line.split(" — ")[0].replace(/ \(session [^)]*\)$/, "");
}

const memory = [
  { label: "Rule", text: memoryLine("Never discard existing evidence") },
  { label: "Test plan", text: memoryLine("We decided to use an empty database") },
  { label: "Ruled out", text: memoryLine("We abandoned rebuilding the database") },
];
const nextCheck = claude.first.reply.split(/(?<=[.!?])\s+|\r?\n/)
  .find((sentence) => /\bv22\b/.test(sentence));

const work = [
  { agent: "A", task: "Read the review note", example: "brief.txt" },
  { agent: "B", task: "Read the same review note", example: "brief.txt" },
  { agent: "C", task: "Run the upgrade test", example: "Existing database" },
  { agent: "D", task: "Run the fresh install test", example: "Empty database" },
];
const separateTests = swarm.stages.upgrade.methods + swarm.stages.fresh.methods;

function pace(frame: number, from: number, to: number) {
  return interpolate(frame, [from, to], [0, 1], {
    extrapolateLeft: "clamp", extrapolateRight: "clamp", easing: Easing.inOut(Easing.cubic),
  });
}

function reveal(frame: number, start = 0, distance = 18): React.CSSProperties {
  const p = pace(frame, start, start + 18);
  return { opacity: p, transform: "translateY(" + ((1 - p) * distance) + "px)" };
}

function Mark() {
  return <span className="mark" aria-hidden="true"><i /><b /></span>;
}

function Label({ children, bright = false }: { children: React.ReactNode; bright?: boolean }) {
  return <span className={bright ? "chip bright" : "chip"}>{children}</span>;
}

function Heading({ frame, kicker, children }: { frame: number; kicker?: string; children: React.ReactNode }) {
  return <header className="scene-heading" style={reveal(frame)}>
    {kicker && <div className="eyebrow">{kicker}</div>}
    <h1>{children}</h1>
  </header>;
}

function Project({ children }: { children?: React.ReactNode }) {
  return <div className="project">
    <span>Migration PR</span><code>{claude.commit}</code>{children}
  </div>;
}

function Laptop({ fold, children }: { fold: number; children: React.ReactNode }) {
  return <div className="laptop">
    <div className="laptop-lid" style={{ transform: "rotateX(" + (fold * -88) + "deg)" }}>
      <div className="screen">{children}</div>
    </div>
    <div className="laptop-base"><i /></div>
  </div>;
}

function Overnight({ frame }: { frame: number }) {
  const fold = pace(frame, 190, 277);
  return <div className="split">
    <div className="split-copy">
      <Heading frame={frame} kicker="Yesterday">
        You close <em>the laptop.</em>
      </Heading>
      <p style={reveal(frame, 20)}>The PR is still open. You’ve worked out what must stay true and what to check next.</p>
    </div>
    <div style={reveal(frame, 8)}>
      <Laptop fold={fold}>
        <div className="panel-head"><span>Claude Code</span><code>{claude.first.id}</code></div>
        <Project />
        <div className="screen-turn" style={reveal(frame, 45, 9)}>
          <span className="eyebrow">Developer · excerpt</span>
          <p>{memory[0].text}</p>
        </div>
        <div className="screen-turn" style={reveal(frame, 80, 9)}>
          <span className="eyebrow">Claude · excerpt</span>
          <p>{nextCheck}</p>
        </div>
      </Laptop>
      <div className="device-status" style={reveal(frame, 234, 8)}><Label>Claude session ended</Label></div>
    </div>
  </div>;
}

function BlankChat({ frame }: { frame: number }) {
  return <div className="split">
    <div className="split-copy">
      <Heading frame={frame} kicker="The next morning">
        Same PR. <em>Empty chat.</em>
      </Heading>
      <p style={reveal(frame, 18)}>The branch is right where you left it. The decisions are in yesterday’s conversation.</p>
    </div>
    <div style={reveal(frame, 6)}>
      <Laptop fold={1 - pace(frame, 8, 60)}>
        <div className="panel-head"><span>Codex</span><span>Fresh session</span></div>
        <Project />
        <div className="empty-chat" style={reveal(frame, 51)}>
          <strong>Start a new chat</strong>
          <div className="empty-prompt"><i /> Ask about this repository</div>
        </div>
      </Laptop>
    </div>
  </div>;
}

function Connector({ frame, start, end }: { frame: number; start: number; end: number }) {
  const done = pace(frame, start, end);
  return <div className="connector" aria-hidden="true">
    <i style={{ width: (done * 100) + "%" }} />
    <b style={{ left: (done * 100) + "%", opacity: done > 0 ? 1 : 0 }} />
  </div>;
}

function MemoryBridge({ frame }: { frame: number }) {
  return <>
    <Heading frame={frame} kicker="Cross-session memory">Give the project <em>a memory.</em></Heading>
    <p className="lead">Decisions and constraints stay with the repo as you switch sessions or coding tools.</p>
    <div className="bridge" style={reveal(frame, 12)}>
      <div className="panel bridge-node">
        <span className="eyebrow">Yesterday</span>
        <strong>Claude Code</strong><span className="muted">Session ended</span>
      </div>
      <Connector frame={frame} start={40} end={112} />
      <div className="panel bridge-node store" style={reveal(frame, 65, 12)}>
        <span className="eyebrow">Same local project</span>
        <strong><Mark /> CogniKernel</strong><span className="muted">Rules, decisions and earlier attempts</span>
      </div>
      <Connector frame={frame} start={149} end={222} />
      <div className="panel bridge-node" style={reveal(frame, 200, 12)}>
        <span className="eyebrow">Today</span>
        <strong>Codex</strong><span className="muted">Fresh session</span>
      </div>
    </div>
    <div className="below" style={reveal(frame, 222, 9)}><Project /></div>
  </>;
}

function PickUp({ frame }: { frame: number }) {
  return <>
    <Heading frame={frame} kicker="Cross-platform memory">Pick up the PR <em>in Codex.</em></Heading>
    <div className="pickup">
      <div className="panel fresh-terminal" style={reveal(frame, 12)}>
        <div className="panel-head"><span>Codex · Fresh thread</span><code>{codex.thread}</code></div>
        <Project />
        <div className="screen-turn" style={reveal(frame, 40, 10)}>
          <span className="eyebrow">CogniKernel connected</span>
          <p>Load the project memory.</p>
        </div>
        <div className="tool-call" style={reveal(frame, 78, 10)}>
          CogniKernel MCP <code>{codex.tool}</code>
        </div>
        <div className="tool-origin" style={reveal(frame, 106, 10)}>
          <Label bright>Read from this repo</Label>
          <span>Source · Claude session <code>{codex.claude_session}</code></span>
        </div>
      </div>
      <div className="panel memory" style={reveal(frame, 93, 13)}>
        <div className="panel-head"><span>What Codex gets back</span><span>Recorded response</span></div>
        {memory.map((item, index) => <div className="memory-row" key={item.label}
          style={reveal(frame, 112 + index * 13, 9)}>
          <span className="eyebrow">{item.label}</span><strong>{item.text}</strong>
        </div>)}
      </div>
    </div>
  </>;
}

function Swarm({ frame }: { frame: number }) {
  return <>
    <Heading frame={frame} kicker="Parallel review">Four agents. <em>One PR.</em></Heading>
    <p className="lead">Review the same migration from a few angles.</p>
    <div className="workers">
      {work.map(({ agent, task, example }, index) => <div key={agent} className="panel worker"
        style={reveal(frame, 21 + index * 11, 19)}>
        <span className="eyebrow">Agent {agent}</span>
        <strong>{task}</strong>
        <div className="worker-input">{example}</div>
        <div className="work-track" aria-hidden="true"><i style={{
          width: (pace(frame, 50 + index * 27, 112 + index * 27) * 100) + "%",
        }} /></div>
      </div>)}
    </div>
    <div className="below" style={reveal(frame, 166, 9)}>
      <span className="muted">The reports are back. What did each agent actually check?</span>
    </div>
  </>;
}

function Audit({ frame }: { frame: number }) {
  const upgradePassed = swarm.workers[2].exit_code === 0;
  const freshPassed = swarm.workers[3].exit_code === 0;
  return <>
    <Heading frame={frame} kicker="Swarm audit">See what <em>actually got checked.</em></Heading>
    <div className="panel audit" style={reveal(frame, 12)}>
      <div className="panel-head"><span>CogniKernel <code>why</code></span><span>Recorded worker evidence</span></div>
      <div className="audit-row duplicate" style={reveal(frame, 34, 11)}>
        <strong>Agents A &amp; B</strong><span>Read a note saying “The upgrade test passes.”</span><code>brief.txt</code><Label>One shared source</Label>
      </div>
      <div className="audit-row" style={reveal(frame, 93, 10)}>
        <strong>Agent C</strong><span>Upgrade with existing data</span><code>pytest · upgrade</code>
        <Label bright={upgradePassed}>{upgradePassed ? "Test passed" : "Test failed"}</Label>
      </div>
      <div className="audit-row" style={reveal(frame, 140, 10)}>
        <strong>Agent D</strong><span>Fresh install from an empty database</span><code>pytest · fresh install</code>
        <Label bright={freshPassed}>{freshPassed ? "Test passed" : "Test failed"}</Label>
      </div>
    </div>
    <div className="counts" style={reveal(frame, 185, 9)}>
      <div><strong>{swarm.stages.repeated.repeats}</strong><span>reports from the same note</span></div>
      <div><strong>{separateTests}</strong><span>separate tests run</span></div>
    </div>
  </>;
}

function Close({ frame }: { frame: number }) {
  return <div className="end">
    <div className="end-brand" style={reveal(frame)}><Mark /> CogniKernel</div>
    <h1 style={reveal(frame, 18)}>Pick up where <em>you left off.</em></h1>
    <p style={reveal(frame, 32)}>Open-source local project memory and swarm audits for Claude Code and Codex.</p>
    <div className="quickstart" style={reveal(frame, 53)}><code>cognikernel init .</code><span>See the README quickstart</span></div>
  </div>;
}

const views = [Overnight, BlankChat, MemoryBridge, PickUp, Swarm, Audit, Close];

function Demo() {
  const frame = useCurrentFrame();
  let start = 0;
  const index = scenes.findIndex((scene) => {
    if (frame < start + scene.duration) return true;
    start += scene.duration;
    return false;
  });
  const local = frame - start;
  const View = views[index];
  const ms = frame / FPS * 1000;
  const cue = narration.find((entry) => entry.start <= ms && ms < entry.end);
  return <AbsoluteFill className="stage">
    <Audio src={staticFile("narration.mp3")} />
    <div className="grid" />
    <header className="brand"><Mark /> CogniKernel</header>
    <main className="scene"><View frame={local} /></main>
    {cue && <div className="narration"><span>{cue.text}</span></div>}
    <footer className="timeline">
      <span>{scenes[index].label}</span>
      <div className="timeline-track"><i style={{ width: ((frame + 1) * 100 / totalFrames) + "%" }} /></div>
    </footer>
  </AbsoluteFill>;
}

registerRoot(() => (
  <Composition id="CogniKernelDemo" component={Demo} durationInFrames={totalFrames} fps={FPS} width={1600} height={900} />
));
