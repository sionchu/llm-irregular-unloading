import raw from './arm.json';

type Pt = [number, number];
export type Shot = { frames: number; marks: Record<string, (Pt[] | null)[]>; count?: { i: number; picked: number; fell: number; hand: number }[] };
export const A = raw as unknown as {
  shots: Record<string, Shot>;
  photo: Record<string, Pt[]>;
  saw: string;
  why: string;
  items: number;
};

// convex hull of projected box corners -> svg points
export const hull = (p: Pt[]) => {
  const s = [...p].sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  const half = (q: Pt[]) => {
    const h: Pt[] = [];
    for (const c of q) {
      while (h.length > 1) {
        const [a, b] = [h[h.length - 2], h[h.length - 1]];
        if ((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]) > 0) break;
        h.pop();
      }
      h.push(c);
    }
    return h.slice(0, -1);
  };
  return [...half(s), ...half([...s].reverse())];
};
