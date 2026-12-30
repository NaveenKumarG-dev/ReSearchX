const SESSION_STORAGE_KEY = 'researchx.session_id';

export function readStoredSessionId(): string | null {
  try {
    const value = window.sessionStorage.getItem(SESSION_STORAGE_KEY);
    return value && value.trim() ? value.trim() : null;
  } catch {
    return null;
  }
}

export function writeStoredSessionId(sessionId: string): void {
  try {
    window.sessionStorage.setItem(SESSION_STORAGE_KEY, sessionId);
  } catch {
    // Ignore storage failures in restricted browsing contexts.
  }
}

export function clearStoredSessionId(): void {
  try {
    window.sessionStorage.removeItem(SESSION_STORAGE_KEY);
  } catch {
    // Ignore storage failures in restricted browsing contexts.
  }
}
