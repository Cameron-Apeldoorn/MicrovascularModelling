import inspect
import psutil

def memory_usage():
    return psutil.virtual_memory().used

def memory_usage_wrapper(func):
    def wrapper(*args, **kwargs):
        # Get the source code of the wrapped function
        source_lines, _ = inspect.getsourcelines(func)

        # Execute the original method only once
        result = func(*args, **kwargs)

        # Get an instance of ExampleClass2
        example_class_2_instance = ExampleClass2()

        # Use a generator to iterate through source lines
        source_lines_iter = iter(source_lines)

        try:
            while True:
                line = next(source_lines_iter)
                print(line.strip())

                # Run the memory monitoring method from ExampleClass2
                memory_used = example_class_2_instance.monitor_memory()
                print(f"Memory Usage: {memory_used} bytes")

        except StopIteration:
            # All lines have been processed
            print(f"Complete")

        # Return the final result of the original method
        return result
    return wrapper

class ExampleClass1:
    @memory_usage_wrapper
    def example_method(self):
        a = 6
        b = 8
        c = a * b
        d = a**b
        list = []
        for i in range(d*100):
            b = c - a
            list.append(i)
            c += i

        f = 8
        return list

class ExampleClass2:
    def monitor_memory(self):
        return memory_usage()

# Create an instance of ExampleClass1
example_class_1_instance = ExampleClass1()

# Call the wrapped method
result = example_class_1_instance.example_method()