// Custom analytics events, in one place. The names are a small fixed
// vocabulary and the properties are categories only: never an ident, a
// coordinate or what somebody typed. Without analytics (--no-analytics, or a
// blocked script) this does nothing.
export const track = (name, props) => {
  try { window.plausible?.(name, props ? { props } : undefined); } catch { /* analytics never breaks the viewer */ }
};
