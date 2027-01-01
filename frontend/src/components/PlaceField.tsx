// depart ou arrivee : recherche a la validation, liste parcourue aux fleches
import { useId, useState, type KeyboardEvent, type ReactNode } from 'react'
import { end, pin, start } from '../design/icons.json'
import { marker } from '../design/lines.gen.json'
import { useGeocode } from '../hooks/useGeocode'
import { t } from '../i18n'
import type { MarkerPoint } from '../types'
import { placeText } from '../place'
import Icon from './Icon'

export default function PlaceField({ kind, point, onSelect, onSearch, onMap }: {
  kind: 'start' | 'end'
  point: MarkerPoint | null
  onSelect: (p: MarkerPoint | null) => void
  onSearch: (open: boolean) => void    // les lieux trouves prennent la place du reste de la saisie
  onMap: () => void
}) {
  const [focused, setFocused] = useState(false)
  const [typed, setTyped] = useState<string | null>(null)   // null = rien en cours de saisie
  const [at, setAt] = useState(-1)
  const { results, loading, asked, search, clear } = useGeocode()
  const id = useId()
  const label = t(kind === 'start' ? 'form.start' : 'form.end')
  const count = results.length + 1                          // la derniere ligne : choisir sur la carte

  const close = () => { setTyped(null); setAt(-1); clear(); onSearch(false) }
  const pick = (i: number) => {
    const r = results[i]
    if (r) onSelect({ lat: parseFloat(r.lat), lng: parseFloat(r.lon), name: r.display_name.split(',')[0] })
    else onMap()
    close()
    setFocused(false)
  }
  const key = (e: KeyboardEvent) => {
    if (e.key === 'Enter') {
      e.preventDefault()
      if (at >= 0) pick(at)
      else if (results.length) pick(0)
      else if (typed?.trim()) { search(typed); onSearch(true) }
    } else if (e.key === 'Escape' && focused) {
      e.stopPropagation()
      close()
      setFocused(false)
    } else if (e.key === 'ArrowDown' || e.key === 'ArrowUp') {
      e.preventDefault()
      setFocused(true)
      setAt(e.key === 'ArrowDown' ? (at + 1) % count : (Math.max(at, 0) - 1 + count) % count)
    }
  }
  const option = (i: number, children: ReactNode) => (
    <li key={i} id={`${id}-${i}`} role="option" aria-selected={i === at} className="line" onPointerDown={e => e.preventDefault()} onClick={() => pick(i)}>
      <span className="pi mute"><Icon icon={pin} size={17} /></span>{children}
    </li>
  )

  return (
    <div className="field">
      <div className="row">
        <Icon icon={kind === 'start' ? start : end} size={12} color={marker[kind]} />
        <input role="combobox" aria-label={label} placeholder={label} enterKeyHint="search" autoComplete="off" spellCheck={false}
          aria-expanded={focused} aria-controls={`${id}-list`} aria-activedescendant={focused && at >= 0 ? `${id}-${at}` : undefined}
          value={typed ?? placeText(point)}
          onFocus={e => { setFocused(true); e.target.select() }}
          onClick={() => setFocused(true)}
          onChange={e => {
            clear()
            setAt(-1)
            onSearch(false)
            setTyped(e.target.value)
            if (!e.target.value) { onSelect(null); setTyped(null) }
          }}
          onKeyDown={key}
          onBlur={() => { close(); setFocused(false) }} />
      </div>
      {focused && (
        <div className="place-list">
          {typed !== null && (loading || (asked && !results.length)) && <p role="status" className="small place-wait">{t(loading ? 'form.searching' : 'form.nothing')}</p>}
          <ul role="listbox" id={`${id}-list`} aria-label={label}>
            {results.map((r, i) => {
              const [name, ...rest] = r.display_name.split(',')
              return option(i, (
                <span className="grow"><span className="cut-text block-text">{name}</span><span className="small cut-text block-text">{rest.slice(0, 2).join(',').trim()}</span></span>
              ))
            })}
            {option(results.length, <span className="grow">{t('form.onMap')}</span>)}
          </ul>
        </div>
      )}
    </div>
  )
}
