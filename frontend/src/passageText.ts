// mots et couleur d'un passage
import { route, trail } from './design/lines.gen.json'
import { t } from './i18n'
import './i18nMore'
import type { Passage } from './passages'
import type { Step } from './steps'
import type { TrackSegment } from './types'

export const passageColor = (p: Passage): string =>
  p.kind === 'trail' || p.kind === 'road' ? (trail as Record<string, string>)[p.grade ?? ''] ?? trail.ungraded : route.line
export const passageName = (p: Passage): string => {
  const name = t(p.drawn ? 'passage.drawn' : `passage.${p.kind}`)
  return p.grade ? `${name} ${p.grade}` : name
}
const ALPINE = ['F', 'PD', 'AD', 'D', 'TD', 'ED']
const weight = (g: string) => /^T\d/.test(g) ? +g[1] : 10 * ALPINE.indexOf(g.replace(/[+-]$/, '')) + (g.endsWith('+') ? 1 : g.endsWith('-') ? -1 : 0)
// nom d'une etape : "Sentier T1 à T2", et jamais "relevée" si un morceau est dessine
export function stepName(step: Step, list: Passage[]): string {
  const own = step.of.map(i => list[i]).filter(p => p.kind === step.kind)
  const grades = [...new Set(own.flatMap(p => p.grade ?? []))].sort((a, b) => weight(a) - weight(b))
  const some = own.some(p => p.drawn), all = own.every(p => p.drawn)
  const kind = t(all && some ? 'passage.drawn' : some ? 'passage.mixed' : `passage.${step.kind}`)
  const top = grades[grades.length - 1]
  return !top ? kind : step.kind === 'trail' && grades.length > 1 ? t('passage.grades', { name: kind, from: grades[0], to: top }) : `${kind} ${top}`
}

// celle qui porte le plus long morceau
export const mainSource = ({ parts, from, to }: Passage): TrackSegment['source'] | 'drawn' | 'unknown' => {
  const shared = (s: Passage['parts'][number]) => Math.min(to, s.to_km) - Math.max(from, s.from_km)
  const best = parts.length ? parts.reduce((a, b) => shared(b) > shared(a) ? b : a) : null
  return best ? best.trace?.origin === 'drawn' ? 'drawn' : best.source : 'unknown'
}
export const sourceText = (p: Passage): string => [...new Set(p.parts.map(s => t(s.trace?.origin === 'drawn' ? 'source.drawn' : `source.${s.source}`)))].join(', ') || t('source.unknown')
