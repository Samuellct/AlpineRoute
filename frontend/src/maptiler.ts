// sans cle : fonds IGN seuls, pas de relief. trim : une espace dans le .env suffit a la rendre fausse
export const MT_KEY = (import.meta.env.VITE_MAPTILER_KEY ?? '').trim()
