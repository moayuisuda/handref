declare global {
  interface Window {
    /** Set by the native host from Cargo's package version. Absent on the website. */
    handrefVersion?: string;
  }
}

export const repository = 'moayuisuda/handref';
export const releases = 'https://github.com/' + repository + '/releases';
