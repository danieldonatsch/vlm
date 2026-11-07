import torch


def get_device(args):
    """Determines if cuda, mps or cpu is used.

    :param args: An args object as it comes from ArgumentParser with the boolean value args.no_gpu.
        It can be set to force CPU usage. Default is to use an available GPU.
    :return: torch.device
    """
    use_cuda = not args.no_gpu and torch.cuda.is_available()
    use_mps = not args.no_gpu and torch.backends.mps.is_available()

    if use_cuda:
        return torch.device("cuda")
    if use_mps:
        return torch.device("mps")

    return torch.device("cpu")


def log_message(log_file, message: str):
    """log_messages writes to the given file and prints to the terminal both.

    It simply combines file.write() and print() into one function call.

    :param log_file: open file handle
    :param message: (str) text to print/writ
    :return: None
    """
    """Print a message and write the same message to the run log."""
    print(message)
    log_file.write(message + '\n')
    log_file.flush()