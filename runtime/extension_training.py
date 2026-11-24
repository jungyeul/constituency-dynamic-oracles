"""Continue native Stanza training with durable development history and patience."""
import json
import math
from pathlib import Path
import re

DEV_SCORE = re.compile(r'^\s*Dev score\s*\(\s*(\d+)\):\s*([-+0-9.eE]+)\s*$', re.MULTILINE)


def save_json(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def read_history(log_files, completed):
    rows = {}
    for file in log_files:
        for epoch, score in DEV_SCORE.findall(Path(file).read_text(errors='replace')):
            epoch, score = int(epoch), float(score)
            if not math.isfinite(score):
                raise ValueError('Nonfinite development F1 in saved history')
            if epoch <= completed:
                rows[epoch] = dict(epoch=epoch, dev_f1=score, source='saved baseline log')
    if set(rows) != set(range(1, completed + 1)):
        raise ValueError(f'Incomplete saved development history through pass {completed}')
    return [rows[epoch] for epoch in range(1, completed + 1)]


def stop_reason(completed, best_epoch, cap, patience):
    if completed >= cap:
        return 'total_pass_cap'
    if completed - best_epoch >= patience:
        return 'development_patience'
    return None


class TrainingFinished(Exception):
    """Raised only after the final optimizer checkpoint is durably saved."""
    def __init__(self, reason, trainer):
        super().__init__(reason)
        self.trainer = trainer


class DevelopmentMonitor:
    def __init__(self, checkpoint, history, checkpoint_file, history_file, cap=200, patience=20):
        self.cap, self.patience = cap, patience
        self.checkpoint_file = Path(checkpoint_file).resolve()
        self.history_file = Path(history_file)
        self.history = list(checkpoint.get('extension_history', history))
        completed = checkpoint['epochs_trained']
        if [row['epoch'] for row in self.history] != list(range(1, completed + 1)):
            raise ValueError('Development history does not match the saved optimizer checkpoint')
        if not checkpoint.get('optimizer_state_dict') or not checkpoint.get('scheduler_state_dict'):
            raise ValueError('Continuation requires saved optimizer and scheduler state')
        if not 0 < checkpoint['best_epoch'] <= completed:
            raise ValueError('Checkpoint has no valid saved development best')
        best = self.history[checkpoint['best_epoch'] - 1]
        if abs(best['dev_f1'] - checkpoint['best_f1']) > 0.00001:
            raise ValueError('Saved development history disagrees with the checkpoint best')
        best['dev_f1'] = checkpoint['best_f1']
        self.completed, self.best_epoch, self.best_f1 = completed, checkpoint['best_epoch'], checkpoint['best_f1']
        self.current_epoch = None
        self.reason = stop_reason(completed, self.best_epoch, cap, patience)
        self.publish()

    def publish(self):
        save_json(self.history_file, dict(completed_passes=self.completed, best_epoch=self.best_epoch,
            best_dev_f1=self.best_f1, consecutive_nonimproving_passes=self.completed-self.best_epoch,
            total_pass_cap=self.cap, patience=self.patience, stop_reason=self.reason, history=self.history))

    def observe(self, epoch, score):
        score = float(score)
        if not math.isfinite(score) or epoch != self.completed + 1:
            raise ValueError('Development observations must advance by one complete pass')
        self.history = [row for row in self.history if row['epoch'] < epoch]
        self.history.append(dict(epoch=epoch, dev_f1=score, source='development evaluation'))

    def install(self):
        import torch
        from stanza.models.constituency import parser_training
        from stanza.models.constituency.trainer import Trainer
        self.original_iterate = parser_training.iterate_training
        self.original_epoch = parser_training.train_model_one_epoch
        self.original_dev = parser_training.run_dev_set
        self.original_save = Trainer.save

        def epoch(number, *args, **kwargs):
            self.current_epoch = number
            return self.original_epoch(number, *args, **kwargs)

        def dev(*args, **kwargs):
            result = self.original_dev(*args, **kwargs)
            self.observe(self.current_epoch, result[0])
            return result

        def save(trainer, filename, save_optimizer=True):
            path = Path(filename).resolve()
            original_torch_save = torch.save
            # Keep history in the same atomic file as the corresponding optimizer state.
            def write(payload, destination, *args, **kwargs):
                payload['extension_history'] = self.history
                payload['extension_policy'] = dict(total_pass_cap=self.cap, patience=self.patience)
                temporary = path.with_name(path.name + '.saving')
                original_torch_save(payload, temporary, *args, **kwargs)
                temporary.replace(path)
            torch.save = write
            try:
                self.original_save(trainer, filename, save_optimizer=save_optimizer)
            finally:
                torch.save = original_torch_save
            if path == self.checkpoint_file:
                self.completed, self.best_epoch, self.best_f1 = trainer.epochs_trained, trainer.best_epoch, trainer.best_f1
                self.reason = stop_reason(self.completed, self.best_epoch, self.cap, self.patience)
                self.publish()
                if self.reason:
                    raise TrainingFinished(self.reason, trainer)

        def iterate(*args, **kwargs):
            if self.reason:
                return args[1] if len(args) > 1 else kwargs['trainer']
            try:
                return self.original_iterate(*args, **kwargs)
            except TrainingFinished as finished:
                # Return through native train() so its normal final model processing still runs.
                return finished.trainer

        parser_training.iterate_training = iterate
        parser_training.train_model_one_epoch, parser_training.run_dev_set, Trainer.save = epoch, dev, save

    def uninstall(self):
        from stanza.models.constituency import parser_training
        from stanza.models.constituency.trainer import Trainer
        parser_training.iterate_training = self.original_iterate
        parser_training.train_model_one_epoch = self.original_epoch
        parser_training.run_dev_set = self.original_dev
        Trainer.save = self.original_save
