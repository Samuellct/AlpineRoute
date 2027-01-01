// fenetre modale native : focus garde dedans puis rendu, Echap et clic dehors pour fermer
import { useLayoutEffect, useRef, type ReactNode } from 'react'

export default function Win({ title, children, onClose }: { title: string; children: ReactNode; onClose: () => void }) {
  const ref = useRef<HTMLDialogElement>(null)
  // avant que react ne retire la fenetre : apres, le navigateur ne rend plus le focus
  useLayoutEffect(() => {
    const d = ref.current!
    d.showModal()
    return () => d.close()
  }, [])
  return (
    <dialog ref={ref} className="win" aria-label={title}
      onCancel={e => { e.preventDefault(); onClose() }}
      onMouseDown={e => { if (e.target === ref.current) onClose() }}>
      <h2>{title}</h2>
      {children}
    </dialog>
  )
}
