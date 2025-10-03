def quick_sort(arr:list, low:int, high:int):
    if low >= high: return
    num = arr[high]
    i, j = low, high
    while i < j:
        while arr[i] <= num and i<j:
            i += 1

        while arr[j] >= num and i<j:
            j -= 1

        arr[i], arr[j] = arr[j], arr[i]

    arr[high], arr[i] = arr[i], arr[high]

    quick_sort(arr, low, i-1)
    quick_sort(arr, i+1, high)

# def quick_sort(arr:list, low:int, high:int):
#     if low >= high:
#         return

#     num = arr[low]
#     i, j = low, high

#     while i <j:
#         while arr[j] >= num and i<j:
#             j -= 1
#         while arr[i] <= num and i<j:
#             i += 1

#         arr[i], arr[j] = arr[j], arr[i]

#     arr[low], arr[i] = arr[i], arr[low]

#     quick_sort(arr, low, i-1)
#     quick_sort(arr, i+1, high)


def main():
    test_list = [4,3,8,1,-1,2,5,4]
    low = 0
    high = len(test_list) -1

    quick_sort(test_list, low, high)
    print(test_list)

if __name__ == '__main__':
    main()
