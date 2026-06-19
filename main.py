import faulthandler

from Experiment import Experiment
from Experiment import log
import time

#helper function to calculate avg time
def calculate_average_times_from_log(file_path):
    """
    Parses output.txt and calculates the average time for each planning step.
    """
    step_data = {}  # Dictionary to store { "step_description": [total_time, count] }

    print("\n" + "-" * 100)
    print(f"calculating avg time from: {file_path}")
    print("-" * 100)

    try:
        with open(file_path, 'r') as f:
            for line in f:
                line = line.strip()
                # taking info from: STEP: planning time - [Description]: [Time]
                marker = "STEP: planning time - "

                if line.startswith(marker):
                    # remove prefix
                    content = line[len(marker):]

                    # Split by the time from string
                    parts = content.rsplit(':', 1)

                    if len(parts) == 2:
                        description = parts[0].strip()
                        time_str = parts[1].strip()

                        try:
                            time_val = float(time_str)

                            # add to dictionary
                            if description not in step_data:
                                step_data[description] = {'total': 0.0, 'count': 0}

                            step_data[description]['total'] += time_val
                            step_data[description]['count'] += 1

                        except ValueError:
                            continue  # Skip lines where time isn't a number

        # Print results
        if not step_data:
            print("No timing data found in file.")
            return

        header = f"{'step':<70} : {'avg time (s)':<15} , {'runs':<5}"
        print(header)
        print("-" * 100)

        total_avg_sum = 0

        for step, data in step_data.items():
            avg_time = data['total'] / data['count']
            total_avg_sum += avg_time
            print(f"{step:<70} : {avg_time:<15.3e} , {data['count']:<5} \n")

        print("-" * 100)
        print(f"{'total average cycle time':<70} : {total_avg_sum:<15.3e} ")

    except FileNotFoundError:
        print(f"Error: The file {file_path} was not found.")

if __name__ == '__main__':
    faulthandler.enable()

    # #experiment 1 planning with visualization
    # exp1 = Experiment()
    # exp1.plan_experiment()

    # #experiment 2 - research task - planing only for visualisation
    # exp2=Experiment()
    # exp2.plan_experiment_optimised()

    # # experiment 2 - research task planing without visualization - planning for lab
    # exp2=Experiment()
    # exp2.visual=False
    # exp2.plan_experiment_optimised()


    #find average time per run for exp 1
    # avg_run=0
    # for _ in range(100):
    #     t1=time.time()
    #     exp1 = Experiment()
    #     exp1.visual=False
    #     exp1.plan_experiment()
    #     t2=time.time()
    #     avg_run+=(t2-t1)
    #     log(msg="running time is {:.2f}".format(t2-t1))
    # log(msg="Avg running time is {:.2f}".format(avg_run/100))
    #
    # #calculate avg time for each step
    # calculate_average_times_from_log(r"./outputs/exp1avg/exp1avgoutput.txt")


    avg_run = 0
    for _ in range(100):
        t1 = time.time()
        exp2=Experiment()
        exp2.visual = False
        exp2.plan_experiment_optimised()
        t2 = time.time()
        avg_run += (t2 - t1)
        log(msg="running time is {:.2f}".format(t2 - t1))
    log(msg="Avg running time is {:.2f}".format(avg_run / 100))

    #calculate avg time for each step
    calculate_average_times_from_log(r"./outputs/output.txt")
    # calculate_average_times_from_log(r"./outputs/exp2avg/exp2avgoutput.txt")
