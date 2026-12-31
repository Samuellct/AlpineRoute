// ce qui vient d'etre supprime, retablissable quelques secondes
import { t } from '../i18n'
import { deletions, restore } from '../state/deletions'
import { useStore } from '../state/store'

export default function UndoBar() {
  const list = useStore(deletions).filter(d => d.status !== 'sending')
  if (!list.length) return null
  return (
    <div className="absolute z-30 bottom-[calc(var(--profile-h)+0.75rem)] left-1/2 -translate-x-1/2 w-max max-w-[calc(100vw-1.5rem)] flex flex-col gap-1">
      {list.map(d => (
        <div key={`${d.kind}-${d.id}`} role="status"
          className="flex items-center gap-3 rounded bg-gray-950 border border-gray-600 px-3 py-2 text-sm text-white shadow-lg">
          <span className="truncate">{t(d.status === 'failed' ? 'undo.failed' : 'undo.deleted', { name: d.name })}</span>
          {d.status === 'waiting' && (
            <button onClick={() => restore(d)} className="shrink-0 font-medium text-green-400 hover:text-green-300 underline cursor-pointer">
              {t('undo.restore')}
            </button>
          )}
        </div>
      ))}
    </div>
  )
}
