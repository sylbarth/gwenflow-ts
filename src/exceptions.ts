/** Base class for all errors raised by gwenflow. */
export class GwenflowError extends Error {
  constructor(message: string, options?: ErrorOptions) {
    super(message, options);
    this.name = new.target.name;
  }
}

/** The caller misused the library (a missing key, exclusive options...). */
export class UserError extends GwenflowError {}

/** A provider refused or failed a request; `cause` holds the SDK's own error. */
export class ModelError extends GwenflowError {}

/** A background response was still running after `maxWaitMs`; it was cancelled. */
export class BackgroundResponseTimeoutError extends GwenflowError {}
