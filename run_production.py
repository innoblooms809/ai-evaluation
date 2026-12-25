"""Start the evaluator with one model instance and no file watcher."""

import uvicorn


if __name__ == "__main__":
    uvicorn.run("pipeline6:app", host="0.0.0.0", port=8006, workers=1, reload=False)
