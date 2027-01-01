// volet a droite, ou du bas au telephone. Echap le ferme
import type { ReactNode } from 'react'
import { close } from '../design/icons.json'
import { useEscape } from '../hooks/useEscape'
import { usePanelFocus } from '../hooks/usePanelFocus'
import { t } from '../i18n'
import { useDisplay } from '../state/context'
import Icon from './Icon'

export default function Panel({ title, className = '', children }: { title: string; className?: string; children: ReactNode }) {
  const [, setDisplay] = useDisplay()
  const ref = usePanelFocus<HTMLElement>()
  const shut = () => setDisplay({ panel: null })
  useEscape(shut)
  return (
    <aside ref={ref} tabIndex={-1} className={`panel surface ${className}`} aria-label={title}>
      <div className="panel-head">
        <h2 className="title grow">{title}</h2>
        <button type="button" className="icon-btn" aria-label={t('common.close')} onClick={shut}><Icon icon={close} size={17} /></button>
      </div>
      <div className="panel-body">{children}</div>
    </aside>
  )
}
