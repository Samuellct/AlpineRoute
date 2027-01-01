// choix exclusif : un seul arret de tabulation, les fleches changent
import type { KeyboardEvent } from 'react'

export default function Seg<T extends string>({ label, options, value, onChange }: {
  label: string
  options: { id: T; text: string }[]
  value: T
  onChange: (id: T) => void
}) {
  const move = (e: KeyboardEvent<HTMLDivElement>) => {
    const step = /^Arrow(Right|Down)$/.test(e.key) ? 1 : /^Arrow(Left|Up)$/.test(e.key) ? -1 : 0
    if (!step) return
    e.preventDefault()
    const i = (options.findIndex(o => o.id === value) + step + options.length) % options.length
    ;(e.currentTarget.children[i] as HTMLElement).focus()
    onChange(options[i].id)
  }
  return (
    <div role="radiogroup" aria-label={label} className="seg" onKeyDown={move}>
      {options.map(o => (
        <button key={o.id} type="button" role="radio" aria-checked={o.id === value} tabIndex={o.id === value ? 0 : -1}
          onClick={() => onChange(o.id)}>{o.text}</button>
      ))}
    </div>
  )
}
