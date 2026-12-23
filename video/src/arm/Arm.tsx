import React, { useState } from 'react';
import { AbsoluteFill, Easing, Freeze, Img, OffthreadVideo, Series, continueRender, delayRender, interpolate, staticFile, useCurrentFrame } from 'remotion';
import { C, FPS } from '../theme';
import { A, hull } from './data';

const S = (s: number) => Math.round(s * FPS);
const cl = { extrapolateLeft: 'clamp', extrapolateRight: 'clamp' } as const;
const ease = { ...cl, easing: Easing.out(Easing.cubic) };
const FONT = 'Pretendard, sans-serif';

let loaded = false;
const useFonts = () => {
  const [h] = useState(() => (loaded ? null : delayRender('fonts')));
  if (h !== null && !loaded) {
    loaded = true;
    const f = [['Medium', '500'], ['SemiBold', '600'], ['Bold', '700']].map(([n, w]) => new FontFace('Pretendard', `url(${staticFile(`arm/Pretendard-${n}.woff2`)})`, { weight: w }));
    Promise.all(f.map((x) => x.load())).then((l) => {
      l.forEach((x) => (document as any).fonts.add(x));
      continueRender(h);
    });
  }
};

const Rise: React.FC<{ at?: number; children: React.ReactNode; style?: React.CSSProperties }> = ({ at = 0, children, style }) => {
  const f = useCurrentFrame();
  return <div style={{ ...style, opacity: interpolate(f, [at, at + 8], [0, 1], cl), transform: `translateY(${interpolate(f, [at, at + 12], [16, 0], ease)}px)` }}>{children}</div>;
};

// a rendered shot; holds its last frame
const Clip: React.FC<{ name: string; pos?: string; style?: React.CSSProperties; mark?: { id: number; color: string }[] }> = ({ name, pos, style, mark = [] }) => {
  const f = useCurrentFrame();
  const s = A.shots[name];
  const i = Math.min(f, s.frames - 1);
  return (
    <div style={{ position: 'absolute', overflow: 'hidden', background: C.panel, ...style }}>
      <Freeze frame={i}>
        <OffthreadVideo src={staticFile(`arm/${name}.mp4`)} muted style={{ width: '100%', height: '100%', objectFit: 'cover', objectPosition: pos }} />
      </Freeze>
      <Outline items={mark.map((m) => ({ ...m, pts: s.marks[m.id]?.[i] ?? null }))} />
    </div>
  );
};

const Outline: React.FC<{ items: { id: number; color: string; pts: any }[]; w?: number; h?: number }> = ({ items, w = 1920, h = 1080 }) => (
  <svg viewBox={`0 0 ${w} ${h}`} preserveAspectRatio="xMidYMid slice" style={{ position: 'absolute', inset: 0, width: '100%', height: '100%' }}>
    {items.filter((m) => m.pts).map((m) => (
      <polygon key={m.id} points={hull(m.pts).map((p) => p.join(',')).join(' ')} fill={m.color} fillOpacity={0.22} stroke={m.color} strokeWidth={w / 320} strokeLinejoin="round" />
    ))}
  </svg>
);

const Badge: React.FC<{ at: number; color: string; children: React.ReactNode; size?: number; style?: React.CSSProperties }> = ({ at, color, children, size = 44, style }) => {
  const f = useCurrentFrame();
  return (
    <div style={{ position: 'absolute', left: 24, top: 24, padding: '10px 22px', borderRadius: 6, background: color, color: '#fff', fontSize: size, fontWeight: 700, ...style,
      opacity: interpolate(f, [at, at + 5], [0, 1], cl), transform: `scale(${interpolate(f, [at, at + 6, at + 11], [0.85, 1.05, 1], cl)})`, transformOrigin: 'left top' }}>{children}</div>
  );
};

// text on the empty dock wall right of the door, so nothing covers the boxes
const Side: React.FC<{ children: React.ReactNode; left?: number }> = ({ children, left = 1440 }) => (
  <div style={{ position: 'absolute', left, right: 16, top: 300, color: C.text, fontWeight: 700, lineHeight: 1.25 }}>{children}</div>
);

// ---- 1. rule: one box out, the wall comes down ----
const HOOK = A.shots.hook.frames + S(1.6);
const Hook: React.FC = () => {
  const end = A.shots.hook.frames - S(0.8);
  return (
    <AbsoluteFill>
      <Clip name="hook" style={{ inset: 0 }} />
      <Side>
        <Rise at={4} style={{ fontSize: 52, fontWeight: 600 }}>박스 하나를<br />뺐더니</Rise>
        <Rise at={end} style={{ fontSize: 80, marginTop: 28, color: C.red }}>14개가<br />같이<br />떨어졌습니다</Rise>
      </Side>
      <Corner>정해진 규칙으로 고른 순서</Corner>
    </AbsoluteFill>
  );
};
const Corner: React.FC<{ children: React.ReactNode }> = ({ children }) => (
  <div style={{ position: 'absolute', left: 80, top: 56, padding: '10px 20px', borderRadius: 6, background: 'rgba(20,21,24,0.72)', color: '#fff', fontSize: 32, fontWeight: 600 }}>{children}</div>
);

// ---- 2. the question ----
const ASK = S(5.5);
const Ask: React.FC = () => (
  <AbsoluteFill>
    <Clip name="wide" style={{ inset: 0 }} />
    <Side left={1500}>
      <Rise at={6} style={{ fontSize: 72 }}>무엇을 먼저,<br />어느 면에서<br />집을까?</Rise>
      <Rise at={34} style={{ fontSize: 38, fontWeight: 600, marginTop: 36, color: C.blue }}>이 판단을 Claude<br />Opus 5.6에게<br />맡겼습니다</Rise>
    </Side>
  </AbsoluteFill>
);

// ---- 3. one decision, step by step ----
const STEPS = ['보기', '검사', '미리 해 보기', '결정', '실행'];
const VX = 48, VY = 164, VW = 1344, VH = 756, RX = VX + VW + 44;
const Loop: React.FC<{ step: number; title: string; children: React.ReactNode; side: React.ReactNode }> = ({ step, title, children, side }) => (
  <AbsoluteFill style={{ background: C.bg, color: C.text }}>
    <div style={{ position: 'absolute', left: VX, right: 48, top: 44, display: 'flex', gap: 12 }}>
      {STEPS.map((s, i) => (
        <div key={s} style={{ flex: 1, padding: '12px 20px', borderRadius: 6, fontSize: 34, fontWeight: 700, background: i === step ? C.blue : C.panel, color: i === step ? '#fff' : i < step ? C.text : '#A3A6AA' }}>
          <span style={{ fontWeight: 500, marginRight: 12 }}>{i + 1}</span>{s}
        </div>
      ))}
    </div>
    {children}
    <div style={{ position: 'absolute', left: RX, right: 48, top: VY, height: VH }}>
      <div style={{ fontSize: 50, fontWeight: 700, lineHeight: 1.25 }}>{title}</div>
      <div style={{ marginTop: 26, fontSize: 33, lineHeight: 1.5, color: C.sub }}>{side}</div>
    </div>
    <div style={{ position: 'absolute', left: VX, right: 48, bottom: 48, fontSize: 28, color: C.dim }}>실제 기록의 7번째 판단입니다. 사진은 Opus가 받은 그대로이고, 판단에 걸린 33초는 줄였습니다.</div>
  </AbsoluteFill>
);
const Photo: React.FC<{ mark?: { id: number; color: string }[] }> = ({ mark = [] }) => (
  <div style={{ position: 'absolute', left: VX, top: VY, width: VW, height: VH, overflow: 'hidden' }}>
    <Img src={staticFile('arm/photo.jpg')} style={{ width: '100%', height: '100%' }} />
    <Outline w={1280} h={720} items={mark.map((m) => ({ ...m, pts: A.photo[m.id] }))} />
  </div>
);
const Row: React.FC<{ at: number; color: string; head: string; body: string }> = ({ at, color, head, body }) => (
  <Rise at={at} style={{ marginBottom: 22, paddingLeft: 20, borderLeft: `6px solid ${color}` }}>
    <div style={{ fontSize: 36, fontWeight: 700, color: C.text }}>{head}</div>
    <div style={{ fontSize: 30 }}>{body}</div>
  </Rise>
);

const LOOK = S(5);
const Look: React.FC = () => (
  <Loop step={0} title="카메라 사진과 박스 목록을 받습니다" side={<>
    <Rise at={14}>번호는 시스템이 붙여 줍니다.</Rise>
    <Rise at={40} style={{ marginTop: 18 }}>목록에는 남은 {A.items}개의 위치, 크기, 무게가 있습니다.</Rise></>}>
    <Photo />
  </Loop>
);

const CHECK = S(6.5);
const Check: React.FC = () => {
  const f = useCurrentFrame();
  const m = [{ id: 37, color: C.red, at: 14 }, { id: 40, color: C.red, at: 50 }, { id: 32, color: C.green, at: 100 }].filter((x) => f >= x.at);
  return (
    <Loop step={1} title="팔이 닿는지, 부딪히는지 검사합니다" side={<>
      <Row at={14} color={C.red} head="37번 안 됨" body="28번에 부딪힘" />
      <Row at={50} color={C.red} head="40번 안 됨" body="28번, 30번에 부딪힘" />
      <Row at={100} color={C.green} head="32번 가능" body="패드를 7cm 올리면 29번을 피함" /></>}>
      <Photo mark={m} />
    </Loop>
  );
};

const P_LEN = Math.max(A.shots.prev32.frames, A.shots.prev28.frames);
const PREV = P_LEN + S(3.2);
const Prev: React.FC = () => {
  const f = useCurrentFrame();
  const w = (1824 - 24) / 2, h = Math.round((w * 9) / 16), y = 250;
  const e32 = A.shots.prev32.frames - 10, e28 = A.shots.prev28.frames - 10;
  const back = P_LEN + S(1.7);
  const rew = interpolate(f, [back, back + S(0.9)], [0, 1], cl);
  return (
    <AbsoluteFill style={{ background: C.bg, color: C.text }}>
      <div style={{ position: 'absolute', left: VX, right: 48, top: 44, display: 'flex', gap: 12 }}>
        {STEPS.map((s, i) => (
          <div key={s} style={{ flex: 1, padding: '12px 20px', borderRadius: 6, fontSize: 34, fontWeight: 700, background: i === 2 ? C.blue : C.panel, color: i === 2 ? '#fff' : i < 2 ? C.text : '#A3A6AA' }}>
            <span style={{ fontWeight: 500, marginRight: 12 }}>{i + 1}</span>{s}
          </div>
        ))}
      </div>
      <div style={{ position: 'absolute', left: VX, top: 158, fontSize: 50, fontWeight: 700 }}>집기 전에 시뮬레이션에서 미리 해 봅니다</div>
      {(['prev32', 'prev28'] as const).map((n, k) => {
        const id = k ? 28 : 32;
        const len = A.shots[n].frames;
        const i = Math.max(0, Math.min(len - 1, f < back ? f : Math.round((len - 1) * (1 - rew))));
        const good = !k;
        return (
          <div key={n} style={{ position: 'absolute', left: VX + k * (w + 24), top: y, width: w, height: h }}>
            <div style={{ position: 'absolute', inset: 0, overflow: 'hidden', background: C.panel }}>
              <Freeze frame={i}><OffthreadVideo src={staticFile(`arm/${n}.mp4`)} muted style={{ width: '100%', height: '100%', objectFit: 'cover' }} /></Freeze>
              <Outline items={[{ id, color: good ? C.green : C.red, pts: f < 45 || f >= back ? A.shots[n].marks[id][i] : null }]} />
            </div>
            <Badge at={k ? e28 : e32} color={good ? C.green : C.red}>{good ? '떨어진 박스 0개' : '떨어진 박스 8개'}</Badge>
            <div style={{ position: 'absolute', left: 0, top: h + 18, fontSize: 40, fontWeight: 700 }}>{id}번을 앞에서 집으면</div>
          </div>
        );
      })}
      <div style={{ position: 'absolute', left: VX, right: 48, bottom: 96, fontSize: 40, fontWeight: 600, color: C.blue, opacity: interpolate(f, [back, back + 6], [0, 1], cl) }}>해 본 뒤에는 처음 상태로 되돌립니다</div>
      <div style={{ position: 'absolute', left: VX, right: 48, bottom: 48, fontSize: 28, color: C.dim }}>Opus가 판단 중에 실제로 돌려 본 시뮬레이션입니다.</div>
    </AbsoluteFill>
  );
};

const DECIDE = S(6.5);
const Decide: React.FC = () => (
  <Loop step={3} title="32번을 앞에서 집기로 합니다" side={<>
    <Rise at={12} style={{ fontSize: 28, color: C.dim }}>Opus가 남긴 이유</Rise>
    <Rise at={18} style={{ color: C.text, fontSize: 36, marginTop: 6 }}>“{A.saw}”</Rise>
    <Rise at={70} style={{ color: C.text, fontSize: 36, marginTop: 24 }}>“{A.why}”</Rise></>}>
    <Photo mark={[{ id: 32, color: C.green }]} />
  </Loop>
);

const EXEC = A.shots.exec32.frames + S(1.4);
const Exec: React.FC = () => {
  const f = useCurrentFrame();
  const e = A.shots.exec32.frames - 12;
  return (
    <Loop step={4} title="로봇 팔이 집어 냅니다" side={<>
      <Rise at={16}>팔은 KR210의 관절 속도 제한 안에서 움직이고, 벽이나 박스에 닿으면 부딪힙니다.</Rise>
      <Rise at={e} style={{ marginTop: 26, color: C.green, fontSize: 44, fontWeight: 700 }}>떨어진 박스 0개</Rise>
      <Rise at={e + 14} style={{ marginTop: 18 }}>그리고 처음부터 다시 봅니다.</Rise></>}>
      <Clip name="exec32" style={{ left: VX, top: VY, width: VW, height: VH }} mark={f < 40 ? [{ id: 32, color: C.green }] : []} />
    </Loop>
  );
};

// ---- 4. same wall, whole run ----
const T_LEN = Math.max(A.shots.tl_rule.frames, A.shots.tl_opus.frames);
const RACE = T_LEN + S(3);
const TWICE = '떨어진 박스를 나중에 집으면 두 곳에 모두 셉니다.';
const Num: React.FC<{ n: number; l: string; color: string; w: number }> = ({ n, l, color, w }) => (
  <div style={{ width: w }}>
    <div style={{ fontSize: 100, fontWeight: 700, lineHeight: 1, color, fontVariantNumeric: 'tabular-nums' }}>{n}</div>
    <div style={{ fontSize: 34, fontWeight: 600, color: C.sub, marginTop: 8 }}>{l}</div>
  </div>
);
const Race: React.FC = () => {
  const f = useCurrentFrame();
  const w = 900, h = 700;
  return (
    <AbsoluteFill style={{ background: C.bg, color: C.text }}>
      <div style={{ position: 'absolute', left: 48, top: 40, fontSize: 50, fontWeight: 700 }}>같은 벽, 박스 40개를 끝까지</div>
      <div style={{ position: 'absolute', right: 48, top: 54, fontSize: 32, color: C.dim }}>빨리 감기, 판단 시간 제외</div>
      {([['tl_rule', '규칙만'], ['tl_opus', 'Claude Opus 5.6 + 미리 해 보기']] as const).map(([n, t], k) => {
        const c = [...(A.shots[n].count ?? [])].reverse().find((x) => x.i <= f) ?? { picked: 0, fell: 0, hand: 0 };
        return (
          <div key={n} style={{ position: 'absolute', left: 48 + k * (w + 24), top: 122, width: w }}>
            <div style={{ position: 'relative', width: w, height: h }}>
              <Clip name={n} pos="15% 50%" style={{ inset: 0 }} />
              <div style={{ position: 'absolute', left: 20, top: 20, padding: '8px 18px', borderRadius: 6, background: k ? C.blue : '#3A3C40', color: '#fff', fontSize: 36, fontWeight: 700 }}>{t}</div>
            </div>
            <div style={{ display: 'flex', marginTop: 26 }}>
              <Num n={c.picked} l="집음" color={C.text} w={260} />
              <Num n={c.fell} l="떨어짐" color={C.red} w={260} />
              <Num n={c.hand} l="사람에게 넘김" color={C.amber} w={300} />
            </div>
          </div>
        );
      })}
      <div style={{ position: 'absolute', left: 48, bottom: 24, fontSize: 26, color: C.dim }}>{TWICE}</div>
    </AbsoluteFill>
  );
};

// ---- 5. all five walls ----
const RES = S(9);
const ROWS: [string, number, number, number, boolean][] = [
  ['규칙만', 84, 98, 0, false],
  ['규칙 + 미리 해 보기', 150, 59, 29, false],
  ['Opus 5.6 + 미리 해 보기 + 사진', 169, 42, 19, true],
  ['Opus 5.6 + 미리 해 보기, 사진 없음', 174, 42, 18, true],
];
const Results: React.FC = () => {
  const f = useCurrentFrame();
  return (
    <AbsoluteFill style={{ background: C.bg, color: C.text, padding: '64px 80px' }}>
      <div style={{ fontSize: 60, fontWeight: 700 }}>벽 5개, 박스 212개 결과</div>
      <div style={{ position: 'absolute', left: 1340, top: 158, width: 500, display: 'flex', fontSize: 32, color: C.sub, fontWeight: 600 }}>
        <div style={{ width: 230, textAlign: 'right' }}>떨어짐</div><div style={{ width: 250, textAlign: 'right' }}>사람에게 넘김</div>
      </div>
      <div style={{ position: 'absolute', left: 80, top: 158, fontSize: 32, color: C.sub, fontWeight: 600 }}>로봇이 집은 박스</div>
      {ROWS.map(([n, p, d, h, o], i) => {
        const u = interpolate(f, [12 + i * 16, 36 + i * 16], [0, 1], ease);
        return (
          <div key={n} style={{ position: 'absolute', left: 80, top: 226 + i * 158, width: 1760, opacity: interpolate(f, [8 + i * 16, 16 + i * 16], [0, 1], cl) }}>
            <div style={{ fontSize: 38, fontWeight: 600 }}>{n}</div>
            <div style={{ position: 'relative', height: 66, marginTop: 10 }}>
              <div style={{ position: 'absolute', left: 0, top: 0, width: 1160, height: 66, background: C.panel, borderRadius: 4 }} />
              <div style={{ position: 'absolute', left: 0, top: 0, width: (1160 * p * u) / 212, height: 66, background: o ? C.blue : '#8A8E94', borderRadius: 4 }} />
              <div style={{ position: 'absolute', left: 22, top: 8, fontSize: 42, fontWeight: 700, color: '#fff' }}>{Math.round(p * u)}</div>
              <div style={{ position: 'absolute', left: 1260, width: 230, textAlign: 'right', top: 4, fontSize: 48, fontWeight: 700, color: C.red }}>{d}</div>
              <div style={{ position: 'absolute', left: 1490, width: 250, textAlign: 'right', top: 4, fontSize: 48, fontWeight: 700, color: C.amber }}>{h}</div>
            </div>
          </div>
        );
      })}
      <Rise at={100} style={{ position: 'absolute', left: 80, right: 80, bottom: 92, fontSize: 44, fontWeight: 700 }}>미리 해 보기가 가장 큰 차이를 만들었고, Opus가 더 집었습니다. 사진은 도움이 되지 않았습니다.</Rise>
      <div style={{ position: 'absolute', left: 80, bottom: 40, fontSize: 28, color: C.dim }}>{TWICE}</div>
    </AbsoluteFill>
  );
};

// ---- 6. what this does not show ----
const END = S(7);
const End: React.FC = () => (
  <AbsoluteFill style={{ background: C.bg, color: C.text, padding: '150px 160px' }}>
    <div style={{ fontSize: 64, fontWeight: 700 }}>아직 확인하지 못한 것</div>
    {['실물 로봇이 아니라 시뮬레이션입니다', '박스 위치와 크기는 카메라가 아니라 정답값을 줬습니다', '벽마다 한 번씩만 돌려서 작은 차이는 우연일 수 있습니다', 'Opus는 한 번 판단하는 데 벽에 따라 평균 32~74초가 걸렸습니다'].map((t, i) => (
      <Rise key={t} at={12 + i * 16} style={{ fontSize: 46, fontWeight: 500, marginTop: i ? 34 : 60 }}>{t}</Rise>
    ))}
    <Rise at={90} style={{ position: 'absolute', left: 160, bottom: 110, fontSize: 32, color: C.dim }}>Isaac Sim, KUKA KR210. 움직임은 기록 그대로이고 창고 배경과 박스 질감은 영상용입니다.</Rise>
  </AbsoluteFill>
);

const PARTS: [string, number, React.FC][] = [
  ['hook', HOOK, Hook], ['ask', ASK, Ask], ['look', LOOK, Look], ['check', CHECK, Check], ['prev', PREV, Prev], ['decide', DECIDE, Decide], ['exec', EXEC, Exec],
  ['race', RACE, Race], ['results', RES, Results], ['end', END, End],
];
export const ARM_DUR = PARTS.reduce((a, p) => a + p[1], 0);
export const ArmVideo: React.FC = () => {
  useFonts();
  return (
    <AbsoluteFill style={{ background: C.bg, fontFamily: FONT, wordBreak: 'keep-all' }}>
      <Series>{PARTS.map(([k, d, P]) => <Series.Sequence key={k} durationInFrames={d}><P /></Series.Sequence>)}</Series>
    </AbsoluteFill>
  );
};
