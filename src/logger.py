"""
JSON-lines logger: results/<run_name>/{episodes,train,diagnostics}.jsonl + config.yaml.
"""

import json
import os
from dataclasses import asdict
import yaml

def _to_py(o):
    """
    Fallback converter for json.dumps. 

    Turns NumPy/torch scalars into plain Python numbers and anything else into 
    a string.

    Args: 
        o: an object json cannot serialize on its own.

    Returns: 
        A JSON-serializable value.
    """
    # If the object has an .item() method (like a PyTorch/NumPy tensor/scalar), extract its
    # Python value. Otherwise, convert the object to its string representation as a fallback.
    return o.item() if hasattr(o, "item") else str(o) 

class Logger: 
    """
    Writes on JSON object per line to a separate file for each named stream 
    (episodes, trian, diagnostics), so analysis code can load each with pandas.
    """
    def __init__(self, run_dir: str, cfg=None):
        """
        Creates the run folder and saves the config next to the logs.

        Args: 
            run_dir (str): folder for this run's files.
            cfg (Config | None): config to save as config.yaml, if given.

        Returns: 
            None
        """
        # Ensure the target run directory exists (creates parent directories as needed)
        os.makedirs(run_dir, exist_ok=True)
        self.run_dir = run_dir

        # Initialize a dictionary to cache open file handles for each logging stream 
        self._files = {}

        # If a configuration object was provided, serialize it to a YAML file inside the run 
        # directory
        if cfg is not None:
            with open(os.path.join(run_dir, "config.yaml"), "w") as f: 
                yaml.safe_dump(asdict(cfg), f)

    def log(self, stream: str, record: dict):
        """
        Appends one record to a stream's file. The file is opened on first use
        and flushed on evry write, so a crashed run still leaves usable logs.

        Args: 
            stream (str): stream name, which becomes <stream>.jsonl.
            record (dict): values to write. Must be JSON-serializable.

        Returns: 
            None
        """
        # Check if a file handle for this stream is already open
        f = self._files.get(stream) 

        # If it hasn't been opened yet, create/open the .jsonl file in write mode and cache it
        if f is None: 
            f = open(os.path.join(self.run_dir, f"{stream}.jsonl"), "w")
            self._files[stream] = f

        # Serialize the record dictionary to a JSON string (using the fallback for
        # non-standard types) and write it with a newline
        f.write(json.dumps(record, default = _to_py) + "\n")

        # Immediately flush the buffer to disk to prevent data loss if the program crashes
        f.flush()

    def close(self): 
        """
        Closes every open log file.

        Args: 
            None

        Returns: 
            None
        """
        # Iterate through all active file handles and close them
        for f in self._files.values():
            f.close()

    def write_yaml(self, name: str, data: dict): 
        """
        Writes one YAML file into the run folder (e.g. provenance.yaml).

        Args: 
            name (str): file name inside the run folder.
            data (dict): contents to write. 

        Returns: 
            None
        """
        with open(os.path.join(self.run_dir, name), "w") as f: 
            yaml.safe_dump(data, f, sort_keys=False)