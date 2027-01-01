// un passage de la fiche : nature, longueur, heure ; au clic, d'ou vient le trace et comment l'eviter
import { useEffect, useRef, useState, type CSSProperties, type ReactNode } from 'react'
import { avoid, caret, ferrata, glacier, offtrail, trace, trail, undo } from '../design/icons.json'
import { formatDate, formatMeters } from '../format'
import { t } from '../i18n'
import '../i18nMore'
import type { Passage } from '../passages'
import { passageColor, passageName, sourceText } from '../passageText'
import { formatHour } from '../sun'
import Icon from './Icon'
import Sign from './Sign'

export function PassageIcon({ passage: p }: { passage: Passage }) {
  return (
    <span className="pi">
      {p.kind === 'steep' ? <Sign deg={p.deg!} />
        : p.kind === 'glacier' ? <Icon icon={glacier} className="text-ice" />
          : <Icon icon={{ trail, road: trail, offtrail, gpx: trace, via_ferrata: ferrata }[p.kind]} color={passageColor(p)} />}
    </span>
  )
}

function Detail({ passage: p }: { passage: Passage }) {
  const dates = [...new Set(p.parts.map(s => s.observed).filter((d): d is string => !!d))].sort()
  const years = [...new Set(p.parts.flatMap(s => s.glacier_years ?? []))].sort()
  const own = p.kind === 'trail' || p.kind === 'gpx' || p.kind === 'via_ferrata'
  return (
    <>
      <p>{p.deg === null ? t('passage.slopeUnknown') : t('passage.slope', { deg: p.deg })}</p>
      <p>{t('passage.at', { km: p.from.toFixed(1).replace('.', ',') })}</p>
      {own && !p.grade && <p>{t('passage.ungraded')}</p>}
      <p>{t('passage.source', { source: sourceText(p) })}{dates.length > 0 && `, ${formatDate(dates[0])}`}</p>
      {p.drawn && <p>{t('alert.notSurveyed')}</p>}
      {p.kind === 'glacier' && years.length > 0 && <p>{t('alert.outlines', { years: years.join(' à ') })}</p>}
    </>
  )
}

// plusieurs passages sous une ligne ; un passage choisi sur la carte l'ouvre
export function Group({ icon, text, small, side, inside, bar, children }: {
  icon?: ReactNode
  text: string
  small?: string
  side?: ReactNode
  inside: boolean
  bar?: string
  children: ReactNode
}) {
  const [asked, setAsked] = useState<boolean | null>(null)
  const open = asked ?? inside
  return (
    <li className={bar && 'step'} style={bar ? { '--bar': bar } as CSSProperties : undefined}>
      <button type="button" className="line" aria-expanded={open} onClick={() => setAsked(!open)}>
        {icon && <span className="pi">{icon}</span>}
        <span className="grow">{text}{small && <span className="small block-text">{small}</span>}</span>
        {side}<Icon icon={caret} size={14} className="turn" />
      </button>
      {open && <div className="inner">{children}</div>}
    </li>
  )
}

export default function PassageLine({ passage: p, icon, name, small, lean, bar, hour, open, avoided, canAvoid, onToggle, onAvoid }: {
  passage: Passage
  icon?: boolean
  name?: string       // a la place du sien
  small?: ReactNode
  lean?: boolean      // ni longueur ni heure
  bar?: string        // etape du parcours : couleur du trait
  hour: number | null
  open: boolean
  avoided: boolean
  canAvoid: boolean
  onToggle: () => void
  onAvoid: () => void
}) {
  const ref = useRef<HTMLLIElement>(null)
  // ouvert depuis la carte ou l'alerte : la ligne vient a l'ecran
  useEffect(() => { if (open) ref.current?.scrollIntoView({ block: 'nearest' }) }, [open])
  return (
    <li ref={ref} className={`${open ? 'open' : ''} ${avoided ? 'out' : ''} ${bar ? 'step' : ''}`} style={bar ? { '--bar': bar } as CSSProperties : undefined}>
      <button type="button" className="line" aria-expanded={open} onClick={onToggle}>
        {icon && <PassageIcon passage={p} />}
        <span className="grow">{name ?? passageName(p)}{small && <span className="small block-text">{small}</span>}</span>
        {!lean && <span className="len">{formatMeters(p.meters)}</span>}
        {!lean && hour !== null && <span className="hour">{formatHour(hour)}</span>}
        {bar && <Icon icon={caret} size={14} className="turn" />}
      </button>
      {open && (
        <div className="more">
          <Detail passage={p} />
          {canAvoid && (
            <button type="button" className="btn edge" onClick={onAvoid}>
              <Icon icon={avoided ? undo : avoid} size={15} />{t(avoided ? 'passage.keep' : 'passage.avoid')}
            </button>
          )}
        </div>
      )}
    </li>
  )
}
