// le parcours en quelques etapes : sentiers voisins ensemble, petits bouts avales. Les passages restent dessous
import type { Passage } from './passages'

export interface Step {
  kind: Passage['kind']
  meters: number
  ice: boolean          // sur glacier pour plus de la moitie
  of: number[]          // indices des passages
}

const SHORT_M = 200, SHORT_OFF_M = 50
// T1 et T2 se marchent, T3 et T4 demandent parfois les mains, T5 et T6 sont alpins
const band = (p: Passage) => p.kind === 'trail' ? `t${p.grade ? Math.ceil(+p.grade[1] / 2) : 0}` : p.kind
const onFoot = (p: Passage) => p.kind === 'trail' || p.kind === 'road'

export function stepsOf(list: Passage[]): Step[] {
  const ground = list.map((p, i) => ({ p, i })).filter(({ p }) => p.kind !== 'steep' && p.kind !== 'glacier')
  const runs: { key: string; of: number[] }[] = []
  for (const { p, i } of ground) {
    const last = runs[runs.length - 1]
    const before = last && list[last.of[0]]
    const tiny = onFoot(p) ? p.meters < SHORT_M && before && onFoot(before) : p.kind === 'offtrail' && p.meters < SHORT_OFF_M && !!before
    if (last && (tiny || last.key === band(p))) last.of.push(i)
    else runs.push({ key: band(p), of: [i] })
  }
  const ice = list.filter(p => p.kind === 'glacier')
  return runs.map(({ of }) => {
    const from = list[of[0]].from, to = list[of[of.length - 1]].to
    const under = ice.reduce((s, g) => s + Math.max(0, Math.min(to, g.to) - Math.max(from, g.from)), 0)
    return { kind: list[of[0]].kind, meters: of.reduce((s, i) => s + list[i].meters, 0), ice: under > (to - from) / 2, of }
  })
}
