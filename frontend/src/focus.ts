// saisie et fiche se remplacent : le bouton touche disparait avec elle, et le focus retombe sur la page.
// A poser en ref : ne prend le focus que si personne ne l'a
export const takeFocus = (e: HTMLElement | null) => { if (document.activeElement === document.body) e?.focus({ preventScroll: true }) }
