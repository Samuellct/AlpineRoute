// ce qui vient d'etre supprime, retablissable quelques secondes
import { t } from '../i18n'
import { deletions, restore } from '../state/deletions'
import { useStore } from '../state/store'

export default function UndoBar() {
  const list = useStore(deletions).filter(d => d.status !== 'sending')
  if (!list.length) return null
  return (
    <div className="undo">
      {list.map(d => (
        <div key={`${d.kind}-${d.id}`} role="status"
          className="surface row undo-row">
          <span className="cut-text">{t(d.status === 'failed' ? 'undo.failed' : 'undo.deleted', { name: d.name })}</span>
          {d.status === 'waiting' && (
            <button onClick={() => restore(d)} type="button" className="btn text-accent-ink">
              {t('undo.restore')}
            </button>
          )}
        </div>
      ))}
    </div>
  )
}
