/**
 * Runs async tasks one at a time, in arrival order. The GPU worker needs this because its
 * handlers await: without it a new run's prepare would dispose an engine an older probe is
 * still using, and the older probe's result would be posted under the new run's id.
 */
export function serialQueue(onError: (err: unknown) => void): (task: () => Promise<void>) => void {
  let tail = Promise.resolve();
  return (task) => {
    tail = tail.then(task).catch(onError);
  };
}
